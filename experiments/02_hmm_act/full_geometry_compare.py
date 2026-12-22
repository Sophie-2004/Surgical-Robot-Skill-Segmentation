"""Compare HMM7 with HMM7 plus visual distance over complete SutureBot2 episodes."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from shutil import which

import numpy as np

from pickup_geometry_compare import extract, fit_distance, jsonl, load_routes, route_window, write_rows

HERE = Path(__file__).resolve().parent
VIEW = "observation.images.endoscope.left"


def full_episodes(catalog, data, splits):
    info_by_batch = {}
    clips = {}
    for ep in catalog["episodes"]:
        if ep["split"] not in splits:
            continue
        batch, index = ep["batch"], ep["episode_index"]
        root = data / batch / "dvrk_wound_closure"
        if batch not in info_by_batch:
            info_by_batch[batch] = json.loads((root / "meta/info.json").read_text(encoding="utf-8-sig"))
        info = info_by_batch[batch]
        path = root / info["video_path"].format(
            episode_chunk=index // info["chunks_size"], episode_index=index, video_key=VIEW)
        if not path.is_file():
            raise FileNotFoundError(path)
        key = ep["key"]
        if key in clips:
            raise ValueError(f"Duplicate episode: {key}")
        clips[key] = (ep, 0, ep["frames"], "", path)
    return clips


def stats(used, sampled, base, mode):
    return dict(
        frames=len(mode),
        sampled=int(sampled.sum()),
        distance_used=int(used.sum()),
        changed=int(np.count_nonzero(base != mode)),
        hmm7_switches=int(np.count_nonzero(np.diff(base))),
        geometry_switches=int(np.count_nonzero(np.diff(mode))),
    )


def write_paths(args, clips, predictions, routes, run, geometry):
    summaries = []
    for index, (key, clip) in enumerate(clips.items(), 1):
        ep = clip[0]
        prob, mode = route_window(args, clip, predictions[key], routes[key], run, geometry)
        frames, distance, score = predictions[key]
        accepted = score >= args.threshold
        observed = np.full(ep["frames"], np.nan, dtype=np.float32)
        observed[frames[accepted]] = distance[accepted]
        sampled = np.zeros(ep["frames"], dtype=bool)
        sampled[frames] = True
        baseline = routes[key][1]
        if not np.isfinite(prob).all():
            raise ValueError(f"Non-finite HMM posterior: {key}")
        if not accepted.any() and not np.array_equal(baseline, mode):
            raise ValueError(f"Geometry changed a route with no accepted distances: {key}")
        output = args.out / f"{key}.npz"
        partial = output.with_suffix(".tmp.npz")
        np.savez_compressed(partial, probability=prob, mode=mode, distance=observed,
                            sampled=sampled, baseline_mode=baseline)
        partial.replace(output)
        row = dict(episode=key, split=ep["split"], **stats(np.isfinite(observed), sampled, baseline, mode))
        summaries.append(row)
        print(f"HMM [{index}/{len(clips)}] {key}: {row['changed']:,}/{row['frames']:,} changed", flush=True)
    return summaries


def stage_report(args, clips):
    """Read annotations only after all route files were generated."""
    actions_by_batch, result = {}, []
    for key, (ep, _, _, _, _) in clips.items():
        if ep["split"] == "train":
            continue
        batch = ep["batch"]
        if batch not in actions_by_batch:
            path = args.data / batch / "dvrk_wound_closure" / "labels.jsonl"
            grouped = defaultdict(list)
            if path.is_file():
                for label in jsonl(path):
                    if all(k in label for k in ("episode_index", "start_frame", "end_frame", "label")):
                        grouped[int(label["episode_index"])].append(label)
            else:
                print(f"No action label file for post-inference audit: {batch}", flush=True)
            actions_by_batch[batch] = grouped

        labels = actions_by_batch[batch][ep["episode_index"]]
        if not labels:
            continue
        with np.load(args.out / f"{key}.npz") as saved:
            arrays = (np.isfinite(saved["distance"]), saved["sampled"],
                      saved["baseline_mode"], saved["mode"])
        for row in sorted(labels, key=lambda r: int(r["start_frame"])):
            # Same half-open convention used in the local pickup ablation.
            start = max(0, int(row["start_frame"]))
            end = min(ep["frames"], int(row["end_frame"]))
            if start < end:
                result.append(dict(episode=key, split=ep["split"], action=row["label"],
                                   start=start, end_exclusive=end,
                                   **stats(*(array[start:end] for array in arrays))))
    if result:
        write_rows(args.out / "action_coverage.csv", result, list(result[0]))


def split_report(out, summaries):
    groups = defaultdict(list)
    for row in summaries:
        groups[row["split"]].append(row)
    fields = ("frames", "sampled", "distance_used", "changed", "hmm7_switches", "geometry_switches")
    report = []
    for split, rows in groups.items():
        totals = {field: sum(row[field] for row in rows) for field in fields}
        report.append(dict(split=split, episodes=len(rows), **totals,
                           sampled_accept_pct=round(100 * totals["distance_used"] / totals["sampled"], 2),
                           all_frame_change_pct=round(100 * totals["changed"] / totals["frames"], 2)))
    write_rows(out / "split_summary.csv", report, list(report[0]))
    for row in report:
        print(f"{row['split']}: {row['episodes']} episodes, {row['frames']:,} frames, "
              f"{row['distance_used']:,}/{row['sampled']:,} accepted, "
              f"{row['changed']:,} state changes vs HMM7", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, default=HERE / "prepared_expanded")
    p.add_argument("--hmm", type=Path, default=HERE / "hmm7_expanded")
    p.add_argument("--data", type=Path, default=HERE.parents[1] / "data")
    p.add_argument("--gripper", type=Path, default=HERE / "geometry_keypoint_run/best.pt")
    p.add_argument("--needle", type=Path, default=HERE / "geometry_needle_v2/best.pt")
    p.add_argument("--out", type=Path, default=HERE / "full_geometry_stride12")
    p.add_argument("--stride", type=int, default=12)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--threshold", type=float, default=0.30)
    args = p.parse_args()
    if min(args.stride, args.batch, args.threads) < 1 or not 0 <= args.threshold <= 1:
        p.error("Stride, batch and threads must be positive; threshold must be in [0, 1].")

    catalog = json.loads((args.prepared / "episodes.json").read_text(encoding="utf-8-sig"))
    run = json.loads((args.hmm / "hmm.json").read_text(encoding="utf-8-sig"))
    if run["variant"] != "hmm7" or run["data_catalog"] != catalog:
        raise ValueError("HMM7 and the prepared catalog must come from the same run.")
    splits = ("train", "dev", "test", "test_fausto")
    clips = full_episodes(catalog, args.data, splits)
    train = [key for key, clip in clips.items() if clip[0]["split"] == "train"]
    if set(train) != set(run["train_episodes"]) or set(c[0]["split"] for c in clips.values()) != set(splits):
        raise ValueError("Expected the expanded train/dev/Jesse test/Fausto test splits.")
    routes = load_routes(args, clips, run)
    for key in clips:
        source = args.prepared / f"{key}.npz"
        if not source.is_file():
            raise FileNotFoundError(source)
    for executable in ("ffmpeg", "ffprobe"):
        if which(executable) is None:
            raise RuntimeError(f"{executable} is not on PATH in outline1-sb2.")
    print(f"{len(clips)} whole episodes, {sum(c[2] for c in clips.values()):,} frames, "
          f"visual stride {args.stride}", flush=True)

    (args.out / "distance_cache").mkdir(parents=True, exist_ok=True)
    predictions = extract(args, clips)
    geometry = fit_distance(clips, predictions, routes, args.threshold, train)
    summaries = write_paths(args, clips, predictions, routes, run, geometry)
    write_rows(args.out / "episode_summary.csv", summaries, list(summaries[0]))
    split_report(args.out, summaries)
    settings = dict(stride=args.stride, threshold=args.threshold, distance=geometry,
                    baseline=str(args.hmm.resolve()), scope="complete_episodes")
    (args.out / "settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    stage_report(args, clips)
    print(f"Output: {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
