"""Keep V1 target locations and train only category selection and local orientation."""
import argparse
import csv
import math
from collections import Counter
from pathlib import Path
from time import perf_counter

from train_hmm20_thread_targets import CHANNELS, HERE, IGNORE, head_model, save_rows, validate_rows
from train_hmm20_thread_targets_v2 import CLASSES, KINDS, angle_targets, cache_split, predict, summarize


def make_head():
    import torch
    from torch import nn
    from torch.nn import functional as F

    class CandidateHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.category = nn.Sequential(
                nn.Linear(len(KINDS) * (64 + 3) + 256, 32),
                nn.LayerNorm(32), nn.ReLU(), nn.Dropout(0.2),
                nn.Linear(32, len(CLASSES)),
            )
            self.orientation = nn.Sequential(
                nn.Conv2d(64, 16, 3, padding=1), nn.GroupNorm(4, 16), nn.ReLU(),
                nn.Conv2d(16, 2, 1), nn.Tanh(),
            )

        def forward(self, local, context, positions):
            height, width = positions.shape[-2:]
            strengths, peaks = positions.flatten(2).max(dim=2)
            pooled = F.avg_pool2d(local, 3, stride=1, padding=1, count_include_pad=False)
            locations = peaks[:, None].expand(-1, pooled.shape[1], -1)
            patches = pooled.flatten(2).gather(2, locations).transpose(1, 2)
            evidence = torch.stack(
                (strengths, (peaks % width + 0.5) / width, (peaks // width + 0.5) / height), dim=-1
            )
            descriptors = torch.cat((patches, evidence), dim=-1).flatten(1)
            logits = self.category(torch.cat((descriptors, context), dim=1))
            return positions, self.orientation(local), logits

    return CandidateHead()


def cache_candidates(rows, backbone, detector, batch_size, device, shuffle):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    base_loader, categories = cache_split(rows, backbone, batch_size, device, shuffle=False)
    cached = []
    with torch.no_grad():
        for *maps, coords, sizes, classes in base_loader:
            levels = [m.to(device, dtype=torch.float32) for m in maps]
            # Preserve the V1 target logits in float32 to keep the original peak ordering.
            positions = detector(levels)[:, ::2].contiguous().cpu()
            context = levels[-1].mean(dim=(-2, -1)).cpu()
            cached.append((maps[0], context, positions, coords, sizes, classes))
    dataset = TensorDataset(*(torch.cat(parts) for parts in zip(*cached)))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle), categories


def training_loss(outputs, coords, sizes, categories, class_weights):
    from torch.nn import functional as F
    from train_needle_v2 import make_targets

    positions, orientation, logits = outputs
    targets = make_targets(coords[:, ::2], sizes, positions)
    axis, axis_valid = angle_targets(coords, categories)
    weights = targets.amax(dim=1) * axis_valid[:, None, None]
    error = (orientation - axis[:, :, None, None]).square().mean(dim=1)
    direction_loss = (error * weights).sum() / weights.sum().clamp_min(1)
    return F.cross_entropy(logits, categories, weight=class_weights) + direction_loss


def run_epoch(head, loader, device, class_weights, rows=None, optimizer=None):
    import torch

    training = optimizer is not None
    head.train(training)
    total, predictions = 0, []
    with torch.set_grad_enabled(training):
        for local, context, positions, coords, sizes, classes in loader:
            sizes = sizes.to(device)
            outputs = head(local.to(device, dtype=torch.float32), context.to(device), positions.to(device))
            loss = training_loss(outputs, coords.to(device), sizes, classes.to(device), class_weights)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            else:
                start = len(predictions)
                predictions.extend(predict(outputs, sizes, rows[start:start + len(coords)]))
            total += float(loss.detach()) * len(coords)
    return total / len(loader.dataset), predictions


ERROR_COLUMNS = ("angle_error_deg", "known_class_error_px", "predicted_selected_error_px")


def prediction_key(row):
    return (row["episode"], int(row["frame"]), row["arm"], row["target_kind"], row["target_status"])


def read_previous(path, reference):
    if not path.is_file():
        print(f"Comparison file missing: {path}", flush=True)
        return None
    with path.open(encoding="utf-8-sig", newline="") as stream:
        old = list(csv.DictReader(stream))
    if Counter(map(prediction_key, old)) != Counter(map(prediction_key, reference)):
        print(f"Comparison skipped for {path}: validation records differ.", flush=True)
        return None
    for row in old:
        for field in ERROR_COLUMNS:
            row[field] = float(row[field]) if row[field] else None
    return old


def compare(paths, predictions):
    v1, v2 = (read_previous(path, predictions) for path in paths)
    comparison = []
    for name, rows in (("V1", v1), ("V2", v2), ("V3", predictions)):
        if rows is None:
            continue
        for report in summarize(rows):
            comparison.append(dict(model=name, **report))
            if report["target"] == "all":
                print(f"{name}: category={report['correct_kind']}/{report['visible']}, "
                      f"joint@24={report['joint_hit_24px']}/{report['visible']}, "
                      f"joint@24px/30deg={report['joint_hit_24px_30deg']}/{report['visible']}, "
                      f"nonvisible predictions={report['nonvisible_predictions']}/{report['nonvisible']}",
                      flush=True)
    if v1 is not None:
        v1_errors = {prediction_key(r): r["known_class_error_px"] for r in v1}
        deltas = [abs(r["known_class_error_px"] - v1_errors[prediction_key(r)])
                  for r in predictions if r["known_class_error_px"] is not None]
        matched = sum(d <= 0.01 for d in deltas)
        print(f"V1 location audit: {matched}/{len(deltas)} known-class errors match within 0.01 px. "
              f"Max difference: {max(deltas, default=0):.4f} px.", flush=True)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=HERE / "hmm20_thread_labelpack")
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--v1", type=Path, default=HERE / "hmm20_thread_model/best.pt")
    parser.add_argument("--v1-dev", type=Path, default=HERE / "hmm20_thread_model/dev_predictions.csv")
    parser.add_argument("--v2-dev", type=Path, default=HERE / "hmm20_thread_model_v2/dev_predictions.csv")
    parser.add_argument("--out", type=Path, default=HERE / "hmm20_thread_model_v3")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.threads) < 1:
        parser.error("Epochs, batch and thread count must be positive.")

    import torch
    from train_needle_v2 import HEIGHT, WIDTH, prepare_backbone

    rows = validate_rows(args.pack, args.labels or args.pack / "hmm20_thread_labels.csv")
    train = [r for r in rows if r["split"] == "train" and (r["coords"] != IGNORE).any()]
    dev = [r for r in rows if r["split"] == "dev" and (r["coords"] != IGNORE).any()]
    if not train or not dev:
        raise ValueError("No supervised examples in train or dev.")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(args.v1, map_location="cpu", weights_only=True)
    if (tuple(checkpoint["input_size"]) != (WIDTH, HEIGHT)
            or tuple(checkpoint["channels"]) != CHANNELS or not checkpoint["flip_left"]):
        raise ValueError("The selected checkpoint does not match the V1 thread detector.")
    backbone = prepare_backbone(pretrained=False).to(device)
    backbone.load_state_dict(checkpoint["backbone"])
    detector = head_model().to(device).requires_grad_(False).eval()
    detector.load_state_dict(checkpoint["head"])
    print(f"Caching frozen V1 candidates on {device}: {len(train)} train, {len(dev)} dev.", flush=True)
    train_loader, categories = cache_candidates(train, backbone, detector, args.batch, device, shuffle=True)
    dev_loader, _ = cache_candidates(dev, backbone, detector, args.batch, device, shuffle=False)
    del backbone, detector

    head = make_head().to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
    counts = torch.bincount(categories, minlength=len(CLASSES)).float()
    class_weights = counts.clamp_min(1).rsqrt().to(device)
    history = []
    best_loss, best_predictions, best_state, best_epoch = math.inf, None, None, None
    for epoch in range(1, args.epochs + 1):
        started = perf_counter()
        train_loss, _ = run_epoch(head, train_loader, device, class_weights, optimizer=optimizer)
        dev_loss, predictions = run_epoch(head, dev_loader, device, class_weights, rows=dev)
        if not (math.isfinite(dev_loss) and math.isfinite(train_loss)):
            raise ValueError(f"Non-finite loss at epoch {epoch}.")
        report = next(summarize(predictions))
        history.append(dict(epoch=epoch, train_loss=train_loss, dev_loss=dev_loss,
                            seconds=round(perf_counter()-started, 2), **report))
        print(f"Epoch {epoch:02}/{args.epochs} dev_loss={dev_loss:.4f} "
              f"joint@24={report['joint_hit_24px']}/{report['visible']}, "
              f"joint@24px/30deg={report['joint_hit_24px_30deg']}/{report['visible']}", flush=True)
        if dev_loss < best_loss:
            best_loss, best_predictions, best_epoch = dev_loss, predictions, epoch
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in head.state_dict().items()}

    args.out.mkdir(parents=True, exist_ok=True)
    comparison = compare((args.v1_dev, args.v2_dev), best_predictions)
    save_rows(args.out / "comparison.csv", comparison)
    save_rows(args.out / "history.csv", history)
    save_rows(args.out / "dev_predictions.csv", best_predictions)
    save_rows(args.out / "dev_metrics.csv", list(summarize(best_predictions)))
    partial = args.out / "best.pt.part"
    torch.save(dict(backbone=checkpoint["backbone"], detector=checkpoint["head"], head=best_state,
                    input_size=(WIDTH, HEIGHT), classes=CLASSES, channels=CHANNELS, flip_left=True,
                    angle_encoding="cos2_sin2", geometry="thread_targets_v3", best_epoch=best_epoch,
                    dev_loss=best_loss), partial)
    partial.replace(args.out / "best.pt")
    print(f"Best dev-loss epoch: {best_epoch}. Outputs: {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
