"""Train and compare two needle landmarks using the existing SutureBot2 label pack."""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from train_geometry_keypoints import HEIGHT, POINTS, WIDTH, read_pack

NEEDLE = ("needle_tip", "needle_axis")
INDICES = [POINTS.index(p) for p in NEEDLE]


def read_images(items):
    images, labels, sizes = [], [], []
    for key, path, points in items:
        with Image.open(path) as image:
            w, h = image.size
            rgb = image.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
        images.append(torch.from_numpy(np.array(rgb)).permute(2, 0, 1))
        sizes.append((w, h))
        pair = [points[i] for i in INDICES]
        if any(p is not None and not (0 <= p[0] < w and 0 <= p[1] < h) for p in pair):
            raise ValueError(f"Needle keypoint outside image: {key}")
        labels.append([p if p is not None else (-1, -1) for p in pair])
    return torch.stack(images), torch.tensor(labels, dtype=torch.float32), torch.tensor(sizes)


def prepare_backbone(pretrained=True):
    from torchvision.models import ResNet18_Weights, resnet18

    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    return nn.ModuleList([
        nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1),
        net.layer2, net.layer3,
    ]).requires_grad_(False).eval()


def features(backbone, images):
    mean = images.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = images.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    x = (images - mean) / std
    maps = []
    for stage in backbone:
        x = stage(x)
        maps.append(x)
    return maps


class NeedleHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.projections = nn.ModuleList(nn.Conv2d(c, 24, 1) for c in (64, 128, 256))
        self.fusion = nn.Sequential(
            nn.Conv2d(72, 48, 3, padding=1), nn.GroupNorm(8, 48), nn.ReLU(),
            nn.Conv2d(48, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(),
            nn.Conv2d(32, 2, 1),
        )

    def forward(self, maps):
        size = maps[0].shape[-2:]
        levels = [F.interpolate(project(x), size=size, mode="bilinear", align_corners=False)
                  for project, x in zip(self.projections, maps)]
        return self.fusion(torch.cat(levels, dim=1))


@torch.no_grad()
def cache_features(backbone, images, coords, sizes, batch, device, flip=False):
    cached = [[], [], []]
    for inputs in images.split(batch):
        inputs = inputs.to(device, dtype=torch.float32) / 255
        for dest, level in zip(cached, features(backbone, inputs)):
            dest.append(level.cpu().half())
    maps = [torch.cat(parts) for parts in cached]
    if flip:
        flipped = cache_features(backbone, images.flip(-1), coords, sizes, batch, device)
        mirrored = coords.clone()
        mirrored[..., 0] = torch.where(
            coords[..., 0] >= 0, sizes[:, None, 0] - 1 - coords[..., 0], coords[..., 0]
        )
        maps = [torch.cat((a, b)) for a, b in zip(maps, flipped.tensors[:3])]
        coords, sizes = torch.cat((coords, mirrored)), torch.cat((sizes, sizes))
    return TensorDataset(*maps, coords, sizes)


def make_targets(coords, sizes, logits):
    height, width = logits.shape[-2:]
    y, x = torch.meshgrid(torch.arange(height, device=logits.device),
                          torch.arange(width, device=logits.device), indexing="ij")
    center = (coords + 0.5) * coords.new_tensor([width, height]) / sizes[:, None] - 0.5
    squared = (x - center[..., 0, None, None]).square() + (y - center[..., 1, None, None]).square()
    return torch.exp(-squared / 4.5) * (coords[..., 0] >= 0)[..., None, None]


def decode(logits, sizes):
    h, w = logits.shape[-2:]
    peak, flat = logits.flatten(2).max(dim=-1)
    xy = torch.stack((flat % w, flat // w), dim=-1)
    return ((xy + 0.5) * sizes[:, None, :] / xy.new_tensor([w, h]) - 0.5).cpu(), peak.sigmoid().cpu()


def old_model(path, device):
    def block(cin, cout, stride=1, dilation=1):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint["width"], checkpoint["height"], tuple(checkpoint["points"])) != (WIDTH, HEIGHT, POINTS):
        raise ValueError("Baseline checkpoint metadata differs from the original six-point model.")
    model = nn.Sequential(
        block(3, 16, 2), block(16, 32, 2), block(32, 32),
        block(32, 32, dilation=2), block(32, 32, dilation=4),
        block(32, 32, dilation=8), nn.Conv2d(32, len(POINTS), 1),
    )
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


@torch.no_grad()
def predict(loader, predict_logits, device):
    coords, scores = [], []
    for *inputs, sizes in loader:
        logits = predict_logits(*[x.to(device, dtype=torch.float32) for x in inputs])
        xy, peak = decode(logits, sizes.to(device))
        coords.append(xy)
        scores.append(peak)
    return torch.cat(coords).numpy(), torch.cat(scores).numpy()


def evaluate(truth, xy, scores):
    visible = truth[..., 0] >= 0
    errors = np.linalg.norm(xy - truth, axis=-1)
    errors[~visible] = np.nan
    a, b = truth[:, 1] - truth[:, 0], xy[:, 1] - xy[:, 0]
    paired = visible.all(axis=1) & (np.linalg.norm(a, axis=1) > 0)
    valid_angle = paired & (np.linalg.norm(b, axis=1) > 0)
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    angle = np.degrees(np.arctan2(np.abs(cross), (a * b).sum(axis=1)))
    angle[~valid_angle] = np.nan
    summary = []
    for i, point in enumerate(NEEDLE):
        err = errors[visible[:, i], i]
        pos, neg = scores[visible[:, i], i], scores[~visible[:, i], i]
        cmp = pos[:, None] - neg[None, :]
        summary.append(dict(
            metric=point, visible=len(pos), hidden=len(neg),
            mean_px=float(err.mean()) if len(err) else None,
            median_px=float(np.median(err)) if len(err) else None,
            within_12px=float((err <= 12).mean()) if len(err) else None,
            visible_peak=float(pos.mean()) if len(pos) else None,
            hidden_peak=float(neg.mean()) if len(neg) else None,
            visibility_auc=float(((cmp > 0) + 0.5 * (cmp == 0)).mean()) if cmp.size else None,
        ))
    summary.append(dict(
        metric="needle_direction", paired_frames=int(paired.sum()),
        angle_valid_frames=int(valid_angle.sum()),
        median_direction_deg=float(np.median(angle[valid_angle])) if valid_angle.any() else None,
        median_axis_deg=float(np.median(np.minimum(angle[valid_angle], 180 - angle[valid_angle])))
        if valid_angle.any() else None,
    ))
    return summary, errors, angle


def write_csv(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=Path("geometry_labelpack"))
    parser.add_argument("--baseline", type=Path, default=Path("geometry_keypoint_run/best.pt"))
    parser.add_argument("--out", type=Path, default=Path("geometry_needle_v2"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1:
        parser.error("--epochs and --batch must be positive")
    if args.out.exists():
        parser.error(f"Output directory already exists: {args.out}. Choose a new --out.")
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    groups = read_pack(args.pack)
    train_images, train_coords, train_sizes = read_images(groups["train"])
    dev_images, dev_coords, dev_sizes = read_images(groups["dev"])
    truth = dev_coords.numpy()
    baseline = old_model(args.baseline, device)
    print(f"Evaluating baseline on {len(dev_images)} dev frames ({device}).", flush=True)
    raw_dev = DataLoader(TensorDataset(dev_images, dev_sizes), batch_size=args.batch)
    old_xy, old_scores = predict(raw_dev, lambda x: baseline(x / 255)[:, INDICES], device)
    del baseline

    print("Loading ImageNet weights and caching backbone features.", flush=True)
    backbone = prepare_backbone().to(device)
    train_data = cache_features(backbone, train_images, train_coords, train_sizes, args.batch, device, flip=True)
    dev_data = cache_features(backbone, dev_images, dev_coords, dev_sizes, args.batch, device)
    train_loader = DataLoader(train_data, batch_size=args.batch, shuffle=True)
    dev_loader = DataLoader(TensorDataset(*dev_data.tensors[:3], dev_sizes), batch_size=args.batch)
    head = NeedleHead().to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
    args.out.mkdir()
    history, best = [], math.inf

    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        head.train()
        for *maps, coords, sizes in train_loader:
            logits = head([x.to(device, dtype=torch.float32) for x in maps])
            target = make_targets(coords.to(device), sizes.to(device), logits)
            loss = F.binary_cross_entropy_with_logits(logits, target, weight=1 + 40 * target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        head.eval()
        xy, scores = predict(dev_loader, lambda *x: head(x), device)
        summary, errors, _ = evaluate(truth, xy, scores)
        dev_px = float(np.nanmean(errors))
        history.append(dict(epoch=epoch, dev_mean_px=dev_px,
                            needle_tip_mean_px=summary[0]["mean_px"], needle_axis_mean_px=summary[1]["mean_px"],
                            seconds=round(time.perf_counter() - start, 2)))
        print(f"Epoch {epoch:02}/{args.epochs}: dev_mean_px={dev_px:.2f}, {history[-1]['seconds']:.1f}s", flush=True)
        if dev_px < best:
            best, best_epoch, best_xy, best_scores = dev_px, epoch, xy, scores
            torch.save(dict(backbone=backbone.state_dict(), head=head.state_dict(), epoch=epoch,
                            input_size=(WIDTH, HEIGHT), points=NEEDLE), args.out / "best.pt")

    metrics, frames = [], []
    for version, xy, scores in (("v1", old_xy, old_scores), ("v2", best_xy, best_scores)):
        summary, errors, angle = evaluate(truth, xy, scores)
        metrics.extend(dict(model=version, **row) for row in summary)
        for i, ((episode, frame), _, _) in enumerate(groups["dev"]):
            row = dict(model=version, episode=episode, frame=frame,
                       direction_deg=float(angle[i]) if np.isfinite(angle[i]) else None)
            for j, name in enumerate(NEEDLE):
                row.update({name + "_x": float(xy[i, j, 0]), name + "_y": float(xy[i, j, 1]),
                            name + "_score": float(scores[i, j]),
                            name + "_error_px": float(errors[i, j]) if np.isfinite(errors[i, j]) else None,
                            name + "_visible": int(truth[i, j, 0] >= 0)})
            frames.append(row)
    write_csv(args.out / "comparison.csv", metrics)
    write_csv(args.out / "dev_predictions.csv", frames)
    write_csv(args.out / "history.csv", history)
    print(json.dumps({"best_epoch": best_epoch, "comparison": metrics}, indent=2), flush=True)


if __name__ == "__main__":
    main()
