"""Fit one fixed two-state Gaussian HMM, then filter each full episode causally."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "01_hmm7_pilot"))
from run_suturebot2_hmm import STATE_KEYS
from suturebot_hmm20 import (ARMS, FEATURES, STATE_ONLY, decode, emissions,
                            features, fit, forward, segment_rows)


def observations(states, fps, variant):
    stamp = np.rint(np.arange(len(states)) * (1e9 / fps)).astype(np.int64)
    rows = [dict(zip(STATE_KEYS, r), timestamp=int(t)) for r, t in zip(states, stamp)]
    windows = (12,) if variant == "hmm7" else (12, 4, 24)
    arrays, names = [], []
    for w in windows:
        cols = STATE_ONLY if w == 12 else (17, 18, 19)
        indices = [a * len(FEATURES) + col for a in range(len(ARMS)) for col in cols]
        arrays.append(features(rows, [], w, 0.0001)[:, indices])
        names.extend(f"{arm}_{FEATURES[col]}_w{w}" for arm in ARMS for col in cols)
    return np.hstack(arrays), names


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, default=HERE / "prepared")
    p.add_argument("--variant", choices=("hmm7", "multiscale"), default="hmm7")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    meta = json.loads((args.prepared / "episodes.json").read_text(encoding="utf-8"))
    entries = meta["episodes"]
    out = args.out or (HERE / "hmm7" if args.variant == "hmm7" else HERE.parent / "03_multiscale/hmm")
    out.mkdir(parents=True, exist_ok=True)
    paths = {ep["key"]: args.prepared / f"{ep['key']}.npz" for ep in entries}

    def read(ep):
        with np.load(paths[ep["key"]]) as d:
            return observations(d["state"], ep["fps"], args.variant)

    train = [ep for ep in entries if ep["split"] == "train"]
    training = [read(ep) for ep in train]
    print(f"Fitting {args.variant} on {len(train)} episodes, {sum(len(x[0]) for x in training):,} frames",
          flush=True)
    model = fit([x[0] for x in training], 18, [])
    run = dict(variant=args.variant, features=training[0][1],
               train_episodes=[ep["key"] for ep in train], data_catalog=meta,
               enter=0.70, exit=0.30, confirm=3, iterations=18,
               parameters={k: v.tolist() for k, v in model.items()})
    with (out / "segments.csv").open("w", newline="", encoding="utf-8-sig") as spans, (
            out / "episodes_summary.csv").open("w", newline="", encoding="utf-8-sig") as summary:
        sw, ew = csv.writer(spans), csv.writer(summary)
        sw.writerow(("episode", "split", "first_frame", "last_frame_inclusive", "hmm_mode"))
        ew.writerow(("episode", "split", "frames", "coarse_frames", "fine_frames", "switches"))
        for ep in entries:
            x, _ = read(ep)
            x = np.clip((x - model["center"]) / model["scale"], -12, 12)
            prob = forward(emissions(x, model["means"], model["var"]),
                           model["initial"], model["transition"])[:, 1]
            modes = decode(prob, 0.70, 0.30, 3)
            np.savez(out / f"{ep['key']}.npz", probability=prob, mode=modes)
            segments = list(segment_rows(modes))
            ew.writerow((ep["key"], ep["split"], len(modes), len(modes) - int(modes.sum()),
                         int(modes.sum()), len(segments) - 1))
            sw.writerows((ep["key"], ep["split"], start, end, mode) for start, end, mode in segments)
            print(f"{ep['key']}: {len(segments) - 1} switches", flush=True)
    (out / "hmm.json").write_text(json.dumps(run, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
