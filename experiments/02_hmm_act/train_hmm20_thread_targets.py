"""Train and validate the HMM20 suture target detector from the local label pack."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

HERE = Path(__file__).resolve().parent
KINDS = ("thread", "tail", "loop")
CHANNELS = tuple(f"{kind}_{point}" for kind in KINDS for point in ("target", "axis"))
IGNORE, ABSENT = -2.0, -1.0


def validate_rows(pack, labels):
    frames = json.loads((pack / "frames.json").read_text(encoding="utf-8-sig"))
    manifest = {(r["episode"], r["frame"]): r for r in frames}
    if len(manifest) != len(frames):
        raise ValueError("Duplicate frame in frames.json.")
    root = pack.resolve()
    rows, seen = [], set()
    with labels.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["episode"], int(row["frame"])
            arm = row["arm"]
            if (key not in manifest or (key, arm) in seen or arm not in ("left", "right")
                    or row["split"] not in ("train", "dev")
                    or row["split"] != manifest[key]["split"]):
                raise ValueError(f"Bad frame, arm, split, or duplicate in line {stream.line_num}: {key} {arm}")
            seen.add((key, arm))
            path = (root / manifest[key]["image"]).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise FileNotFoundError(path)
            target_kind = row["target_kind"]
            coords = np.full((len(CHANNELS), 2), ABSENT, dtype=np.float32)
            for field in ("target", "axis"):
                if row[field + "_status"] not in ("visible", "hidden", "unmarked"):
                    raise ValueError(f"Invalid {field} status for {key} {arm}")
            if target_kind in KINDS:
                offset = 2 * KINDS.index(target_kind)
                for i, field in enumerate(("target", "axis")):
                    status = row[field + "_status"]
                    if status == "visible":
                        coords[offset+i] = float(row[field + "_x"]), float(row[field + "_y"])
                        if not np.isfinite(coords[offset+i]).all() or (coords[offset+i] < 0).any():
                            raise ValueError(f"Invalid coordinates for {key} {arm}")
                    elif status == "unmarked":
                        coords[offset+i] = IGNORE
                if row["target_status"] != "visible":
                    if row["axis_status"] == "visible":
                        raise ValueError(f"Visible axis without a visible target for {key} {arm}")
                    coords[offset+1] = IGNORE
                if row["target_status"] == "unmarked":
                    coords[:] = IGNORE
            elif target_kind == "uncertain":
                coords[:] = IGNORE
            elif target_kind not in ("other", "inactive"):
                raise ValueError(f"Unknown label {target_kind!r} for {key} {arm}")
            rows.append(dict(episode=key[0], frame=key[1], arm=arm, split=row["split"],
                             kind=target_kind, status=row["target_status"], path=path, coords=coords,
                             annotated_size=(row["view_width"], row["view_height"])))
    by_split = {split: {r["episode"] for r in rows if r["split"] == split}
                for split in ("train", "dev")}
    if not all(by_split.values()) or by_split["train"] & by_split["dev"]:
        raise ValueError("Expected disjoint training and development episodes.")
    for split in by_split:
        counts = Counter((r["arm"], r["kind"]) for r in rows
                         if r["split"] == split and r["status"] == "visible")
        print(f"{split}: {len(by_split[split])} episodes, visible targets {dict(counts)}", flush=True)
        if split == "train" and any(not sum(counts[arm, kind] for arm in ("left", "right"))
                                    for kind in KINDS):
            raise ValueError("Each target class must have at least one visible training example.")
    return rows


def head_model():
    from torch import nn
    from train_needle_v2 import NeedleHead

    head = NeedleHead()
    head.fusion[-1] = nn.Conv2d(32, len(CHANNELS), 1)
    return head


def load_geometry(rows):
    import torch
    from PIL import Image
    from train_needle_v2 import HEIGHT, WIDTH

    images, sizes, coords = [], [], []
    loaded = {}
    for row in rows:
        path = row["path"]
        if path not in loaded:
            with Image.open(path) as image:
                size = image.size
                arr = np.array(image.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR))
                loaded[path] = size, torch.from_numpy(arr).permute(2, 0, 1)
        (w, h), pixels = loaded[path]
        points = row["coords"].copy()
        visible = (points >= 0).all(axis=-1)
        marked_size = row["annotated_size"]
        if all(marked_size) and (int(marked_size[0]), int(marked_size[1])) != (w, h):
            raise ValueError(f"Annotation and image dimensions differ: {path}")
        if (points[visible, 0] >= w).any() or (points[visible, 1] >= h).any():
            raise ValueError(f"Annotated point is outside {path}")
        if row["arm"] == "left":
            pixels = pixels.flip(-1)
            points[visible, 0] = w - 1 - points[visible, 0]
        images.append(pixels)
        sizes.append((w, h))
        coords.append(points)
    return torch.stack(images), torch.as_tensor(np.stack(coords)), torch.tensor(sizes)


def masked_loss(logits, coords, sizes):
    import torch
    from torch.nn import functional as F
    from train_needle_v2 import make_targets

    target = make_targets(coords, sizes, logits)
    defined = (coords[..., 0] != IGNORE)[..., None, None].expand_as(logits)
    per_pixel = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    weights = (1 + 40 * target) * defined
    return (per_pixel * weights).sum(), torch.clamp(weights.sum(), min=1)


def evaluate(head, loader, rows, device):
    import torch
    from train_needle_v2 import decode

    predictions, total, weights = [], 0.0, 0.0
    head.eval()
    with torch.inference_mode():
        for *maps, coords, sizes in loader:
            coords_dev, sizes_dev = coords.to(device), sizes.to(device)
            logits = head([level.to(device, dtype=torch.float32) for level in maps])
            loss, weight = masked_loss(logits, coords_dev, sizes_dev)
            total += float(loss)
            weights += float(weight)
            xy, scores = decode(logits, sizes_dev)
            for point, score, (width, _) in zip(xy.numpy(), scores.numpy(), sizes.numpy()):
                row = rows[len(predictions)]
                # Report in the original image coordinates, including examples mirrored for training.
                if row["arm"] == "left":
                    point[:, 0] = width - 1 - point[:, 0]
                rank = int(np.argmax(score[::2]))
                start = 2 * rank
                predicted = KINDS[rank]
                error, kind_error, angle = None, None, None
                truth_idx = 2 * KINDS.index(row["kind"]) if row["kind"] in KINDS else None
                truth = row["coords"]
                if row["status"] == "visible" and truth_idx is not None:
                    kind_error = float(np.linalg.norm(point[truth_idx] - truth[truth_idx]))
                    error = float(np.linalg.norm(point[start] - truth[truth_idx]))
                    if predicted == row["kind"] and (truth[truth_idx+1] >= 0).all():
                        actual_delta = truth[truth_idx+1] - truth[truth_idx]
                        predicted_delta = point[start+1] - point[start]
                        if np.linalg.norm(actual_delta) > 0 and np.linalg.norm(predicted_delta) > 0:
                            diff = math.atan2(*predicted_delta[::-1]) - math.atan2(*actual_delta[::-1])
                            angle = abs(math.degrees((diff + math.pi / 2) % math.pi - math.pi / 2))
                predictions.append(dict(
                    episode=row["episode"], frame=row["frame"], arm=row["arm"],
                    target_kind=row["kind"], target_status=row["status"], predicted_kind=predicted,
                    predicted_x=float(point[start,0]), predicted_y=float(point[start,1]),
                    score=float(score[start]), axis_x=float(point[start+1,0]),
                    axis_y=float(point[start+1,1]), axis_score=float(score[start+1]),
                    predicted_selected_error_px=error, known_class_error_px=kind_error,
                    angle_error_deg=angle))
    return total / weights, predictions


def metrics(predictions):
    for kind in ("all", *KINDS):
        rows = [r for r in predictions if r["target_status"] == "visible" and
                (kind == "all" or r["target_kind"] == kind)]
        correct = [r for r in rows if r["predicted_kind"] == r["target_kind"]]
        hits = sum(r["predicted_selected_error_px"] <= 24 for r in correct)
        errors = [r["known_class_error_px"] for r in rows]
        angles = [r["angle_error_deg"] for r in correct if r["angle_error_deg"] is not None]
        yield dict(target=kind, visible=len(rows), correct_kind=len(correct), joint_hit_24px=hits,
                   known_class_median_px=float(np.median(errors)) if errors else None,
                   axis_pairs=len(angles), median_axis_error_deg=float(np.median(angles)) if angles else None)


def save_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pack", type=Path, default=HERE / "hmm20_thread_labelpack")
    p.add_argument("--labels", type=Path)
    p.add_argument("--backbone", type=Path, default=HERE / "geometry_needle_v2/best.pt")
    p.add_argument("--out", type=Path, default=HERE / "hmm20_thread_model")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if min(args.threads, args.epochs, args.batch) < 1:
        p.error("Epochs, batch and thread count must be positive.")
    rows = validate_rows(args.pack, args.labels or args.pack / "hmm20_thread_labels.csv")

    import torch
    from torch.utils.data import DataLoader
    from train_needle_v2 import HEIGHT, WIDTH, cache_features, prepare_backbone

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = prepare_backbone(pretrained=False).to(device)
    original = torch.load(args.backbone, map_location="cpu", weights_only=True)
    if tuple(original["input_size"]) != (WIDTH, HEIGHT):
        raise ValueError("Unexpected size in the current needle backbone.")
    backbone.load_state_dict(original["backbone"])
    train = [r for r in rows if r["split"] == "train" and (r["coords"] != IGNORE).any()]
    dev = [r for r in rows if r["split"] == "dev" and (r["coords"] != IGNORE).any()]
    if not train or not dev:
        raise ValueError("No supervised examples in train or dev.")

    print(f"Caching visual features on {device}: {len(train)} train and {len(dev)} labeled dev arms.", flush=True)
    ti, tc, ts = load_geometry(train)
    di, dc, ds = load_geometry(dev)
    train_loader = DataLoader(cache_features(backbone, ti, tc, ts, args.batch, device),
                              batch_size=args.batch, shuffle=True)
    dev_loader = DataLoader(cache_features(backbone, di, dc, ds, args.batch, device), batch_size=args.batch)
    del ti, tc, ts, di, dc, ds
    head = head_model().to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001)
    args.out.mkdir(parents=True, exist_ok=True)
    history = []
    best_loss, best_predictions = math.inf, None
    for epoch in range(1, args.epochs + 1):
        before = perf_counter()
        head.train()
        for *maps, coords, sizes in train_loader:
            logits = head([level.to(device, dtype=torch.float32) for level in maps])
            loss, weight = masked_loss(logits, coords.to(device), sizes.to(device))
            optimizer.zero_grad(set_to_none=True)
            (loss / weight).backward()
            optimizer.step()
        loss, predictions = evaluate(head, dev_loader, dev, device)
        if not math.isfinite(loss):
            raise ValueError(f"Non-finite development loss at epoch {epoch}.")
        summary = next(metrics(predictions))
        entry = dict(epoch=epoch, dev_loss=loss, joint_hit_24px=summary["joint_hit_24px"],
                     visible=summary["visible"], seconds=round(perf_counter()-before, 2))
        history.append(entry)
        print(f"Epoch {epoch:02}/{args.epochs} dev_loss={loss:.4f}, "
              f"joint@24={entry['joint_hit_24px']}/{entry['visible']}, {entry['seconds']:.1f}s", flush=True)
        if loss < best_loss:
            best_loss, best_predictions = loss, predictions
            best = args.out / "best.pt"
            partial = best.with_suffix(".pt.part")
            torch.save(dict(head=head.state_dict(), backbone=backbone.state_dict(), input_size=(WIDTH,HEIGHT),
                            channels=CHANNELS, flip_left=True, best_epoch=epoch, dev_loss=loss,
                            geometry="thread_targets"), partial)
            partial.replace(best)
    save_rows(args.out / "history.csv", history)
    save_rows(args.out / "dev_predictions.csv", best_predictions)
    save_rows(args.out / "dev_metrics.csv", list(metrics(best_predictions)))
    print(f"Outputs: {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
