"""Train six SutureBot2 keypoint heatmaps from the browser label export."""
import argparse
import csv
import json
import math
from pathlib import Path

POINTS = ("left_tip", "left_base", "right_tip", "right_base", "needle_tip", "needle_axis")
WIDTH, HEIGHT, STRIDE = 512, 288, 4


def read_pack(pack):
    page = (pack / "label.html").read_text(encoding="utf-8")
    marker = "const frames = "
    start = page.index(marker) + len(marker)
    frames, _ = json.JSONDecoder().raw_decode(page[start:].lstrip())
    index = {(f["episode"], int(f["frame"])): f for f in frames}
    if len(index) != len(frames):
        raise ValueError("Duplicate frames in label.html")

    groups = {"train": [], "dev": []}
    seen = set()
    with (pack / "geometry_keypoints.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["episode"], int(row["frame"])
            if key not in index or key in seen:
                raise ValueError(f"Unknown or duplicate frame: {key}")
            seen.add(key)
            frame = index[key]
            if row["split"] != frame["split"] or row["view"] != "endoscope.left":
                raise ValueError(f"Split or view mismatch: {key}")
            points = []
            for p in POINTS:
                flag = row[p + "_visible"]
                if flag not in ("0", "1"):
                    raise ValueError(f"Unmarked point: {key}, {p}")
                points.append((int(row[p + "_x"]), int(row[p + "_y"])) if flag == "1" else None)
            groups[frame["split"]].append((key, pack / frame["image"], points))
    missing = index.keys() - seen
    if missing:
        raise ValueError(f"{len(missing)} frames missing from CSV, e.g. {sorted(missing)[:5]}")
    train_ids = {key[0] for key, _, _ in groups["train"]}
    dev_ids = {key[0] for key, _, _ in groups["dev"]}
    if not train_ids or not dev_ids or train_ids & dev_ids:
        raise ValueError("Train and dev must contain separate episodes")
    return groups


def train(groups, out, epochs, batch_size):
    import numpy as np
    import torch
    from PIL import Image
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    grid_y, grid_x = torch.meshgrid(
        torch.arange(HEIGHT // STRIDE), torch.arange(WIDTH // STRIDE), indexing="ij"
    )

    def load_images(items):
        images, coords, sizes = [], [], []
        for key, path, points in items:
            with Image.open(path) as im:
                w, h = im.size
                rgb = im.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
                images.append(torch.from_numpy(np.array(rgb)).permute(2, 0, 1))
            for point in points:
                if point is not None and not (0 <= point[0] < w and 0 <= point[1] < h):
                    raise ValueError(f"Point outside image: {key}, {point}, size={w}x{h}")
            coords.append([p if p is not None else (-1, -1) for p in points])
            sizes.append((w, h))
        return TensorDataset(torch.stack(images), torch.tensor(coords), torch.tensor(sizes))

    def targets(coords, sizes):
        visible = coords[..., 0] >= 0
        # Map between cell centers and pixel centers in the original image.
        scale = coords.new_tensor([WIDTH // STRIDE, HEIGHT // STRIDE])
        center = (coords + 0.5) * scale / sizes[:, None, :] - 0.5
        dx = grid_x.to(device) - center[..., 0, None, None]
        dy = grid_y.to(device) - center[..., 1, None, None]
        heat = torch.exp(-(dx.square() + dy.square()) / 4.5)
        return heat * visible[..., None, None]

    def block(cin, cout, stride=1, dilation=1):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    model = nn.Sequential(
        block(3, 16, 2), block(16, 32, 2), block(32, 32),
        block(32, 32, dilation=2), block(32, 32, dilation=4),
        block(32, 32, dilation=8), nn.Conv2d(32, len(POINTS), 1),
    ).to(device)
    nn.init.constant_(model[-1].bias, -3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    train_data = DataLoader(load_images(groups["train"]), batch_size=batch_size, shuffle=True)
    dev_data = DataLoader(load_images(groups["dev"]), batch_size=batch_size)
    out.mkdir(parents=True, exist_ok=False)
    best = math.inf
    print(f"Training on {device}: {len(train_data.dataset)} train / {len(dev_data.dataset)} dev", flush=True)

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for images, coords, sizes in train_data:
            images, coords, sizes = images.to(device).float() / 255, coords.to(device), sizes.to(device)
            heat = targets(coords, sizes)
            logits = model(images)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, heat, weight=1 + 40 * heat
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)

        model.eval()
        errors, confidences, masks = [], [], []
        with torch.inference_mode():
            for images, coords, sizes in dev_data:
                logits = model(images.to(device).float() / 255)
                _, _, hh, ww = logits.shape
                peaks, indices = logits.flatten(2).max(dim=-1)
                xy = torch.stack((indices % ww, indices // ww), dim=-1).cpu()
                pixels = (xy + 0.5) * sizes[:, None, :] / torch.tensor([ww, hh]) - 0.5
                errors.append(torch.linalg.vector_norm(pixels - coords, dim=-1))
                confidences.append(peaks.sigmoid().cpu())
                masks.append(coords[..., 0] >= 0)
        error, confidence, visible = map(torch.cat, (errors, confidences, masks))
        dev_error = error[visible].mean().item()
        print(f"Epoch {epoch:02}/{epochs}  train_loss={train_loss / len(train_data.dataset):.5f}"
              f"  dev_mean_px={dev_error:.2f}", flush=True)
        if dev_error < best:
            best = dev_error
            metrics = []
            for i, p in enumerate(POINTS):
                valid = visible[:, i]
                e = error[valid, i]
                metrics.append({
                    "point": p,
                    "visible": int(valid.sum()),
                    "hidden": int((~valid).sum()),
                    "mean_error_px": e.mean().item() if e.numel() else None,
                    "within_12px": (e <= 12).float().mean().item() if e.numel() else None,
                    "mean_peak_visible": confidence[valid, i].mean().item() if valid.any() else None,
                    "mean_peak_hidden": confidence[~valid, i].mean().item() if (~valid).any() else None,
                })
            torch.save({"model": model.state_dict(), "width": WIDTH, "height": HEIGHT,
                        "points": POINTS, "epoch": epoch}, out / "best.pt")
            with (out / "dev_metrics.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(metrics[0]))
                writer.writeheader()
                writer.writerows(metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=Path("geometry_labelpack"))
    parser.add_argument("--out", type=Path, default=Path("geometry_keypoint_run"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch) < 1:
        parser.error("--epochs and --batch must be positive")
    groups = read_pack(args.pack)
    for split, items in groups.items():
        print(f"{split}: {len(items)} frames, {len({key[0] for key, _, _ in items})} episodes")
        for i, p in enumerate(POINTS):
            print(f"  {p}: {sum(labels[i] is not None for _, _, labels in items)}/{len(items)} visible")
    if not args.check_only:
        train(groups, args.out, args.epochs, args.batch)


if __name__ == "__main__":
    main()
