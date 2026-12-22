"""Train a suture-target detector with explicit category and local orientation heads."""
import argparse
import csv
import math
from pathlib import Path
from time import perf_counter

import numpy as np

from train_hmm20_thread_targets import HERE, IGNORE, KINDS, load_geometry, save_rows, validate_rows

CLASSES = (*KINDS, "none")


def make_head():
    from torch import nn
    from train_needle_v2 import NeedleHead

    class TargetHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.visual = NeedleHead()
            self.visual.fusion[-1] = nn.Identity()
            self.position = nn.Conv2d(32, len(KINDS), 1)
            self.orientation = nn.Conv2d(32, 2, 1)
            self.category = nn.Sequential(
                nn.AdaptiveAvgPool2d((3, 4)), nn.Flatten(),
                nn.Linear(32 * 3 * 4, 48), nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(48, len(CLASSES)),
            )

        def forward(self, maps):
            features = self.visual(maps)
            return self.position(features), self.orientation(features).tanh(), self.category(features)

    return TargetHead()


def cache_split(rows, backbone, batch_size, device, shuffle):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from train_needle_v2 import cache_features

    images, coords, sizes = load_geometry(rows)
    cached = cache_features(backbone, images, coords, sizes, batch_size, device)
    categories = torch.tensor([
        KINDS.index(row["kind"]) if row["kind"] in KINDS and row["status"] == "visible"
        else len(KINDS) for row in rows
    ])
    loader = DataLoader(TensorDataset(*cached.tensors, categories), batch_size=batch_size, shuffle=shuffle)
    return loader, categories


def angle_targets(coords, categories):
    import torch

    pairs = coords.reshape(len(coords), len(KINDS), 2, 2)
    selected = pairs[torch.arange(len(coords), device=coords.device), categories.clamp(max=len(KINDS)-1)]
    delta = selected[:, 1] - selected[:, 0]
    dx, dy = delta.unbind(dim=1)
    squared_length = dx.square() + dy.square()
    axis = torch.stack((dx.square() - dy.square(), 2 * dx * dy), dim=1)
    axis = axis / squared_length.clamp_min(1e-8)[:, None]
    valid = (selected >= 0).all(dim=(1, 2)) & (squared_length > 0) & (categories < len(KINDS))
    return axis, valid


def losses(outputs, coords, sizes, categories, class_weights):
    import torch
    from torch.nn import functional as F
    from train_needle_v2 import make_targets

    positions, orientation, logits = outputs
    targets = make_targets(coords[:, ::2], sizes, positions)
    weights = 1 + 40 * targets
    position_error = F.binary_cross_entropy_with_logits(positions, targets, reduction="none")
    position_loss = (position_error * weights).sum() / weights.sum()
    axis, axis_valid = angle_targets(coords, categories)
    # Supervise the axis in a small neighborhood of the marked target.
    local_weight = targets.amax(dim=1) * axis_valid[:, None, None]
    local_error = (orientation - axis[:, :, None, None]).square().mean(dim=1)
    angle_loss = (local_error * local_weight).sum() / local_weight.sum().clamp_min(1)
    category_loss = F.cross_entropy(logits, categories, weight=class_weights)
    return position_loss + angle_loss + category_loss


def predict(outputs, sizes, rows):
    import torch
    from train_needle_v2 import decode

    heatmaps, axes, logits = outputs
    points, _ = decode(heatmaps, sizes)
    peaks = heatmaps.flatten(2).argmax(dim=-1)
    local_axes = axes.flatten(2).gather(2, peaks[:, None].expand(-1, 2, -1)).cpu()
    probabilities = logits.softmax(dim=1).cpu()
    results = []
    for row, points_i, axes_i, probs, (width, _) in zip(rows, points, local_axes, probabilities, sizes.cpu()):
        if row["arm"] == "left":
            points_i[:, 0] = width - 1 - points_i[:, 0]
            axes_i[1] = -axes_i[1]
        winner = int(probs.argmax())
        kind, position, axis_deg, axis_error, selected_error, known_error = (
            CLASSES[winner], (None, None), None, None, None, None
        )
        visible = row["kind"] in KINDS and row["status"] == "visible"
        if visible:
            idx = 2 * KINDS.index(row["kind"])
            actual = row["coords"][idx]
            known_error = float(np.linalg.norm(points_i[idx // 2].numpy() - actual))
        if kind != "none":
            position = points_i[winner].tolist()
            axis_x, axis_y = axes_i[:, winner].tolist()
            if math.hypot(axis_x, axis_y) > 1e-6:
                axis_deg = math.degrees(0.5 * math.atan2(axis_y, axis_x)) % 180
            if visible:
                selected_error = float(np.linalg.norm(np.asarray(position) - actual))
                actual_axis = row["coords"][idx + 1]
                if kind == row["kind"] and axis_deg is not None and (actual_axis >= 0).all():
                    dx, dy = actual_axis - actual
                    if dx or dy:
                        axis_error = abs((axis_deg - math.degrees(math.atan2(dy, dx)) + 90) % 180 - 90)
        results.append(dict(
            episode=row["episode"], frame=row["frame"], arm=row["arm"],
            target_kind=row["kind"], target_status=row["status"], predicted_kind=kind,
            predicted_x=position[0], predicted_y=position[1], score=float(probs[winner]),
            axis_deg=axis_deg, predicted_selected_error_px=selected_error,
            known_class_error_px=known_error, angle_error_deg=axis_error,
        ))
    return results


def summarize(predictions):
    visible = [row for row in predictions if row["target_status"] == "visible" and row["target_kind"] in KINDS]
    for kind in ("all", *KINDS):
        rows = visible if kind == "all" else [r for r in visible if r["target_kind"] == kind]
        correct = [r for r in rows if r["target_kind"] == r["predicted_kind"]]
        hits = [r for r in correct if r["predicted_selected_error_px"] <= 24]
        angles = [r["angle_error_deg"] for r in correct if r["angle_error_deg"] is not None]
        errors = [r["known_class_error_px"] for r in rows]
        negatives = [r for r in predictions if r not in visible] if kind == "all" else []
        yield dict(target=kind, visible=len(rows), correct_kind=len(correct), joint_hit_24px=len(hits),
                   known_class_median_px=float(np.median(errors)) if errors else None,
                   axis_pairs=len(angles), median_axis_error_deg=float(np.median(angles)) if angles else None,
                   joint_hit_24px_30deg=sum(r["angle_error_deg"] is not None and r["angle_error_deg"] <= 30 for r in hits),
                   nonvisible=len(negatives),
                   nonvisible_predictions=sum(r["predicted_kind"] != "none" for r in negatives))


def evaluate(head, loader, rows, device, class_weights):
    import torch

    total, predictions = 0, []
    head.eval()
    with torch.inference_mode():
        for *maps, coords, sizes, categories in loader:
            outputs = head([level.to(device, dtype=torch.float32) for level in maps])
            loss = losses(outputs, coords.to(device), sizes.to(device), categories.to(device), class_weights)
            total += float(loss) * len(coords)
            start = len(predictions)
            predictions.extend(predict(outputs, sizes.to(device), rows[start:start + len(coords)]))
    return total / len(rows), predictions


def compare_previous(path, predictions):
    if not path.is_file():
        return
    with path.open(encoding="utf-8-sig", newline="") as stream:
        old = list(csv.DictReader(stream))
    def keys(rows):
        return {(r["episode"], int(r["frame"]), r["arm"], r["target_kind"], r["target_status"]) for r in rows}
    if len(old) != len(predictions) or keys(old) != keys(predictions):
        print("V1 comparison skipped: the validation records differ.", flush=True)
        return
    for row in old:
        for col in ("angle_error_deg", "known_class_error_px", "predicted_selected_error_px"):
            row[col] = float(row[col]) if row[col] else None
    for name, rows in (("V1", old), ("V2", predictions)):
        report = next(summarize(rows))
        print(f"{name}: category={report['correct_kind']}/{report['visible']}, "
              f"joint@24={report['joint_hit_24px']}/{report['visible']}, "
              f"joint@24px/30deg={report['joint_hit_24px_30deg']}/{report['visible']}, "
              f"nonvisible predictions={report['nonvisible_predictions']}/{report['nonvisible']}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, default=HERE / "hmm20_thread_labelpack")
    p.add_argument("--labels", type=Path)
    p.add_argument("--backbone", type=Path, default=HERE / "geometry_needle_v2/best.pt")
    p.add_argument("--out", type=Path, default=HERE / "hmm20_thread_model_v2")
    p.add_argument("--previous", type=Path, default=HERE / "hmm20_thread_model/dev_predictions.csv")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if min(args.threads, args.epochs, args.batch) < 1:
        p.error("Epochs, batch and thread count must be positive.")
    rows = validate_rows(args.pack, args.labels or args.pack / "hmm20_thread_labels.csv")

    import torch
    from train_needle_v2 import HEIGHT, WIDTH, prepare_backbone

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.backbone, map_location="cpu", weights_only=True)
    if tuple(checkpoint["input_size"]) != (WIDTH, HEIGHT):
        raise ValueError("Unexpected size in the current needle backbone.")
    backbone = prepare_backbone(pretrained=False).to(device)
    backbone.load_state_dict(checkpoint["backbone"])
    train = [r for r in rows if r["split"] == "train" and (r["coords"] != IGNORE).any()]
    dev = [r for r in rows if r["split"] == "dev" and (r["coords"] != IGNORE).any()]
    print(f"Caching visual features on {device}: {len(train)} train, {len(dev)} dev.", flush=True)
    train_loader, categories = cache_split(train, backbone, args.batch, device, shuffle=True)
    dev_loader, _ = cache_split(dev, backbone, args.batch, device, shuffle=False)
    counts = torch.bincount(categories, minlength=len(CLASSES)).float()
    class_weights = counts.clamp_min(1).rsqrt().to(device)
    head = make_head().to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
    args.out.mkdir(parents=True, exist_ok=True)

    history = []
    best_loss, best_predictions = math.inf, None
    for epoch in range(1, args.epochs + 1):
        before = perf_counter()
        head.train()
        for *maps, coords, sizes, categories in train_loader:
            outputs = head([level.to(device, dtype=torch.float32) for level in maps])
            loss = losses(outputs, coords.to(device), sizes.to(device), categories.to(device), class_weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        loss, predictions = evaluate(head, dev_loader, dev, device, class_weights)
        if not math.isfinite(loss):
            raise ValueError(f"Non-finite development loss at epoch {epoch}.")
        report = next(summarize(predictions))
        history.append(dict(epoch=epoch, dev_loss=loss, seconds=round(perf_counter() - before, 2), **report))
        print(f"Epoch {epoch:02}/{args.epochs} dev_loss={loss:.4f} "
              f"joint@24={report['joint_hit_24px']}/{report['visible']} axis_pairs={report['axis_pairs']}",
              flush=True)
        if loss < best_loss:
            best_loss, best_predictions = loss, predictions
            best = args.out / "best.pt"
            partial = best.with_suffix(".pt.part")
            torch.save(dict(head=head.state_dict(), backbone=backbone.state_dict(), input_size=(WIDTH, HEIGHT),
                            classes=CLASSES, angle_encoding="cos2_sin2", flip_left=True,
                            best_epoch=epoch, dev_loss=loss, geometry="thread_targets_v2"), partial)
            partial.replace(best)

    save_rows(args.out / "history.csv", history)
    save_rows(args.out / "dev_predictions.csv", best_predictions)
    save_rows(args.out / "dev_metrics.csv", list(summarize(best_predictions)))
    compare_previous(args.previous, best_predictions)
    print(f"Outputs: {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
