"""Compare annotated and predicted gripper-to-needle distances on the same dev frames."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from train_geometry_keypoints import POINTS, read_pack
from train_needle_v2 import old_model, predict, read_images, write_csv

THRESHOLDS = (0.25, 0.30, 0.35, 0.40)


def distances(items, grip_xy, tip_by_frame):
    for i, ((episode, frame), _, points) in enumerate(items):
        tip, score = tip_by_frame[episode, frame]
        tip_ref = points[POINTS.index("needle_tip")]
        for arm in ("left", "right"):
            grip_index = POINTS.index(arm + "_tip")
            grip_ref = points[grip_index]
            row = dict(episode=episode, frame=frame, arm=arm, tip_score=score,
                       tip_visible=int(tip_ref is not None),
                       grip_visible=int(grip_ref is not None),
                       predicted_distance_px=float(np.linalg.norm(grip_xy[i, grip_index] - tip)))
            if tip_ref is not None and grip_ref is not None:
                reference = float(np.linalg.norm(np.asarray(grip_ref) - tip_ref))
                tip_only = float(np.linalg.norm(np.asarray(grip_ref) - tip))
                row.update(reference_distance_px=reference,
                           tip_only_abs_error_px=abs(tip_only - reference),
                           full_abs_error_px=abs(row["predicted_distance_px"] - reference))
            yield row


def summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups["ALL", row["arm"]].append(row)
        groups[row["episode"], row["arm"]].append(row)
    for (episode, arm), subset in sorted(groups.items()):
        reference_count = sum("reference_distance_px" in r for r in subset)
        for threshold in THRESHOLDS:
            kept = [r for r in subset if r["tip_score"] >= threshold]
            scored = [r for r in kept if "reference_distance_px" in r]
            record = dict(episode=episode, arm=arm, threshold=threshold,
                          frames=len(subset), reference_frames=reference_count,
                          kept=len(kept), scored=len(scored),
                          kept_tip_hidden=sum(not r["tip_visible"] for r in kept))
            for mode in ("tip_only", "full"):
                errors = [r[mode + "_abs_error_px"] for r in scored]
                record[mode + "_median_abs_px"] = round(float(np.median(errors)), 2) if errors else None
                record[mode + "_p90_abs_px"] = round(float(np.percentile(errors, 90)), 2) if errors else None
            yield record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, default=Path("geometry_labelpack"))
    parser.add_argument("--predictions", type=Path, default=Path("geometry_needle_v2/dev_predictions.csv"))
    parser.add_argument("--baseline", type=Path, default=Path("geometry_keypoint_run/best.pt"))
    parser.add_argument("--out", type=Path, default=Path("geometry_pickup_distance_audit"))
    args = parser.parse_args()
    items = read_pack(args.pack)["dev"]
    tip_by_frame = {}
    with args.predictions.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["model"] != "v2":
                continue
            key = row["episode"], int(row["frame"])
            if key in tip_by_frame:
                raise ValueError(f"Duplicate V2 prediction: {key}")
            xy = np.array([float(row["needle_tip_x"]), float(row["needle_tip_y"])])
            score = float(row["needle_tip_score"])
            if not np.isfinite(xy).all() or not 0 <= score <= 1:
                raise ValueError(f"Invalid V2 prediction: {key}")
            tip_by_frame[key] = (xy, score)
    if set(tip_by_frame) != {key for key, _, _ in items}:
        raise ValueError("V2 prediction keys do not match the dev manifest.")

    images, _, sizes = read_images(items)
    device = torch.device("cpu")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = old_model(args.baseline, device)
    loader = DataLoader(TensorDataset(images, sizes), batch_size=8)
    grip_xy, _ = predict(loader, lambda x: model(x / 255), device)
    rows = list(distances(items, grip_xy, tip_by_frame))
    stats = list(summary(rows))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "distance_frames.csv", rows)
    write_csv(args.out / "distance_summary.csv", stats)
    print("arm threshold kept scored hidden_kept tip_only_median_px full_median_px full_p90_px")
    for r in stats:
        if r["episode"] == "ALL":
            print(*(r[k] for k in ("arm", "threshold", "kept", "scored", "kept_tip_hidden",
                                   "tip_only_median_abs_px", "full_median_abs_px", "full_p90_abs_px")))
    print(f"Outputs: {args.out}")


if __name__ == "__main__":
    main()
