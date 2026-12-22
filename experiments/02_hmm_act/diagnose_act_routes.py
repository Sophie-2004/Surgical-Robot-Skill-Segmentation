"""Diagnose HMM20 ACT errors from saved routes, feature caches and predictions."""

import argparse
import csv
import json
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

import numpy as np

METRICS = ("normalized_mae", "position_mm", "rotation_deg", "jaw_rad")
SPLITS = ("test", "test_fausto")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def read_mode(folder, episode):
    with np.load(folder / f"{episode}.npz") as data:
        return data["mode"]


def distance_coverage(folder, episode, names, coverage):
    indices = [i for i, name in enumerate(names) if name.endswith("_distance")]
    if len(indices) != 2:
        raise ValueError("Expected one distance column per arm in hmm.json")
    expected = [coverage[episode, name] for name in names]
    candidates = []
    for path in sorted((folder / "feature_cache").glob(f"{episode}_*.npz")):
        with np.load(path) as data:
            if data["finite"].tolist() == expected:
                candidates.append(path)
    if not candidates:
        raise ValueError(f"No feature cache matches feature_coverage.csv for {episode}")

    observed = None
    for path in candidates:
        with np.load(path) as data:
            mask = np.isfinite(data["features"][:, indices]).sum(axis=1)
        if observed is not None and not np.array_equal(observed, mask):
            raise ValueError(f"Ambiguous feature cache for {episode}: {candidates}")
        observed = mask
    return observed


def add(group, errors):
    group[0] += 1
    group[1] += errors
    group[2] += errors[2, 0] < errors[0, 0]


def inspect_split(act_dir, folder, split, names, coverage, stride, groups):
    episodes = {}
    input7 = act_dir / "hmm7" / f"{split}_frames.csv"
    input20 = act_dir / "hmm20" / f"{split}_frames.csv"
    for a, b in zip_longest(read_rows(input7), read_rows(input20)):
        if a is None or b is None or (a["episode"], a["frame"]) != (b["episode"], b["frame"]):
            raise ValueError(f"ACT frame files are not aligned in {split}")
        ep, frame = a["episode"], int(a["frame"])
        if ep not in episodes:
            mode = read_mode(folder, ep)
            observed = distance_coverage(folder, ep, names, coverage)
            if observed.shape != mode.shape:
                raise ValueError(f"Route and feature length differ for {ep}")
            changes = np.r_[0, np.cumsum(mode[1:] != mode[:-1])]
            episodes[ep] = mode, observed, changes
        mode, observed, changes = episodes[ep]
        route = "fine" if mode[frame] == 1 else "coarse"
        if route != b["mode"]:
            raise ValueError(f"HMM20 frame output and saved route differ at {ep}/{frame}")
        errors = np.array([[float(row[f"{prefix}_{m}"]) for m in METRICS]
                           for row, prefix in ((a, "raw"), (a, "routed"), (b, "routed"))])
        if not np.isfinite(errors).all():
            raise ValueError(f"Non-finite ACT error at {ep}/{frame}")
        switched = frame >= stride and changes[frame] > changes[frame - stride]
        for kind, value in (("split", "ALL"), ("episode", ep), ("hmm20_state", route),
                            ("distance_valid_arms", str(observed[frame])),
                            ("route_changed_since_previous_anchor",
                             str(int(switched)) if frame else "first_anchor")):
            add(groups[split, kind, value], errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--act-dir", type=Path, default=Path("act_subset50"))
    parser.add_argument("--hmm20-dir", type=Path, default=Path("hmm20_full_expanded"))
    args = parser.parse_args()
    act_dir, folder = args.act_dir, args.hmm20_dir
    settings = read_json(act_dir / "run_settings.json")
    stride = int(settings["data"]["stride"])
    names = read_json(folder / "hmm.json")["features"]
    coverage = {(r["episode"], r["feature"]): int(r["finite_frames"])
                for r in read_rows(folder / "feature_coverage.csv")}

    groups = defaultdict(lambda: [0, np.zeros((3, len(METRICS))), 0])
    for split in SPLITS:
        inspect_split(act_dir, folder, split, names, coverage, stride, groups)

    out = act_dir / "route_diagnosis.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "group", "value", "frames",
                         *(f"{name}_{metric}" for name in ("raw", "hmm7", "hmm20") for metric in METRICS),
                         "hmm20_minus_raw_nmae", "hmm20_minus_hmm7_nmae",
                         "hmm20_minus_raw_nmae_sum", "hmm20_beats_raw_frames_pct"])
        for (split, kind, value), (count, total, wins) in sorted(groups.items()):
            mean = total / count
            writer.writerow([split, kind, value, count, *mean.ravel(), mean[2, 0] - mean[0, 0],
                             mean[2, 0] - mean[1, 0], total[2, 0] - total[0, 0], 100 * wins / count])

    out = act_dir / "route_sample_counts.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["route", "split", "episode", "anchors", "coarse_anchors", "fine_anchors"])
        for label, route_dir in (("hmm7", Path("hmm7_expanded")), ("hmm20", folder)):
            for row in settings["data"]["episodes"]:
                if row["split"] in ("train", "dev"):
                    mode = read_mode(route_dir, row["key"])[::stride]
                    fine = int(np.count_nonzero(mode == 1))
                    writer.writerow([label, row["split"], row["key"], len(mode), len(mode) - fine, fine])
    print(f"Saved {act_dir / 'route_diagnosis.csv'} and {out}")


if __name__ == "__main__":
    main()
