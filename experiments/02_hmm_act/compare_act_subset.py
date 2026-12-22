"""Compare plain ACT and two saved HMM routes on a shared ACT training subset."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import act
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
METRICS = ("normalized_mae", "position_mm", "rotation_deg", "jaw_rad")


def select_episodes(catalog, fraction):
    groups = defaultdict(list)
    for row in catalog["episodes"]:
        if row["split"] == "train":
            groups[row["batch"]].append(row)

    keep = set()
    for batch, rows in sorted(groups.items()):
        # Sample across the episode-length distribution within each batch.
        rows.sort(key=lambda row: (row["frames"], row["key"]))
        count = max(1, round(len(rows) * fraction))
        selected = [rows[(2 * i + 1) * len(rows) // (2 * count)] for i in range(count)]
        keep.update(row["key"] for row in selected)
        print(f"{batch}: {count}/{len(rows)} ACT training episodes, "
              f"{sum(row['frames'] for row in selected):,} original frames", flush=True)

    return [row for row in catalog["episodes"]
            if row["key"] in keep or row["split"] in ("dev", "test", "test_fausto")]


def complete(dest, name, config, route_id):
    checkpoint = dest / f"{name}.pt"
    log = dest / f"{name}_training.csv"
    if not checkpoint.is_file() or not log.is_file():
        return False
    with log.open(encoding="utf-8-sig", newline="") as file:
        completed = sum(bool(row.get("dev_first_step_mae")) for row in csv.DictReader(file))
    if completed != config["epochs"]:
        return False
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return saved["config"] == config and saved["route_id"] == route_id


def compare(out, splits):
    with (out / "act_comparison.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "episode", "evaluated_frames",
                         *(f"{name}_{metric}" for name in ("raw_act", "hmm7_act", "hmm20_act")
                           for metric in METRICS)])
        for split in splits:
            reports = []
            for folder in ("hmm7", "hmm20"):
                with (out / folder / f"{split}_summary.csv").open(encoding="utf-8-sig", newline="") as report:
                    reports.append(list(csv.DictReader(report)))
            a, b = reports
            if [(row["episode"], row["evaluated_frames"]) for row in a] != [
                    (row["episode"], row["evaluated_frames"]) for row in b]:
                raise ValueError(f"Evaluation anchors differ for {split}")
            for h7, h20 in zip(a, b):
                if not all(np.isclose(float(h7[f"raw_{m}"]), float(h20[f"raw_{m}"]), rtol=1e-5)
                           for m in METRICS):
                    raise ValueError(f"Raw ACT predictions differ for {split}/{h7['episode']}")
                writer.writerow([split, h7["episode"], h7["evaluated_frames"],
                                 *(row[f"{source}_{m}"] for row, source in
                                   ((h7, "raw"), (h7, "routed"), (h20, "routed")) for m in METRICS)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-fraction", type=float, default=0.5)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, default=HERE / "act_subset50")
    args = parser.parse_args()
    if not 0 < args.train_fraction <= 1 or min(args.epochs, args.threads) < 1:
        parser.error("Expected 0 < --train-fraction <= 1 and positive epochs/threads")

    prepared = HERE / "prepared_expanded"
    catalog = act.load_catalog(prepared)
    rows = select_episodes(catalog, args.train_fraction)
    counts = Counter(row["split"] for row in rows)
    splits = [split for split in ("test", "test_fausto") if counts[split]]
    if not counts["train"] or not counts["dev"] or not splits:
        raise ValueError("Expected train, dev, and held-out evaluation episodes")
    print(f"ACT episode counts: {dict(counts)}", flush=True)

    subset = dict(catalog, episodes=rows)
    config = dict(data=subset, chunk=60, seed=0, epochs=args.epochs, batch=24, lr=1e-4, kl=10)
    settings = SimpleNamespace(**{key: value for key, value in config.items() if key != "data"})
    torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "run_settings.json"
    provenance = dict(config, train_fraction=args.train_fraction, device=device)
    if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")) != provenance:
        raise ValueError("Output directory already contains different settings. Choose a new --out.")
    manifest.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(f"ACT device: {device}. Output: {out}", flush=True)

    runs = (
            ("hmm7", HERE / "hmm7_expanded", ("raw", "coarse", "fine")),
            ("hmm20", HERE / "hmm20_full_expanded", ("coarse", "fine")))
    route_ids = {}
    for name, source, _ in runs:
        hmm_bytes = (source / "hmm.json").read_bytes()
        if json.loads(hmm_bytes)["data_catalog"] != catalog:
            raise ValueError(f"Prepared data and HMM catalog do not match: {source}")
        route_ids[name] = hashlib.sha256(hmm_bytes).hexdigest()
        for row in rows:
            route_file = source / f"{row['key']}.npz"
            if not route_file.is_file():
                raise FileNotFoundError(route_file)

    raw = out / "hmm7" / "raw.pt"
    for name, source, policies in runs:
        route_id = route_ids[name]
        episodes = [act.Episode(prepared, source, subset, row) for row in rows]
        norm = act.normalization(episodes)
        dest = out / name
        dest.mkdir(exist_ok=True)
        for policy in policies:
            checkpoint_route = None if policy == "raw" else route_id
            if complete(dest, policy, config, checkpoint_route):
                print(f"Reusing {name}/{policy}", flush=True)
            else:
                print(f"Training {name}/{policy}", flush=True)
                act.train_policy(policy, episodes, norm, config, route_id, settings, device, dest)
        settings.raw = raw
        for split in splits:
            print(f"Evaluating {name}/{split}", flush=True)
            settings.split = split
            act.evaluate(episodes, norm, config, route_id, settings, device, dest)
        del episodes

    compare(out, splits)
    print(f"Saved {out / 'act_comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
