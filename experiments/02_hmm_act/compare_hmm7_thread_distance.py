"""Compare fixed HMM7 with raw and causally screened V3 thread distances."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from shutil import which
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = {"left": 0, "right": 1}
METHODS = ("hmm7", "raw_distance", "screened_distance")
FIELDS = ("distance_norm", "tip_x", "tip_y", "target_x", "target_y")
VIEW = "observation.images.endoscope.left"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path, rows):
    stage = path.with_suffix(".csv.part")
    with stage.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    stage.replace(path)


def load_dev_csv(path, key, frame_count):
    values = np.full((frame_count, 2, len(FIELDS)), np.nan, dtype=np.float32)
    seen = np.zeros((frame_count, 2), dtype=bool)
    dimensions = None
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            frame = int(row["frame"])
            arm = ARMS[row["arm"]]
            size = int(row["view_width"]), int(row["view_height"])
            if dimensions is None:
                dimensions = size
            if (row["episode"] != key or not 0 <= frame < frame_count or
                    seen[frame, arm] or dimensions != size):
                raise ValueError(f"Invalid or duplicate V3 prediction row in {path}")
            seen[frame, arm] = True
            values[frame, arm] = [float(row[field]) if row[field] else np.nan for field in FIELDS]
    if not seen.all():
        raise ValueError(f"Incomplete frame/arm coverage: {path}")
    return values, dimensions


def distances(previous, current, size, jump_px):
    raw = current[:, :, 0].copy()
    raw[~np.isfinite(raw)] = np.nan
    if np.any(raw[np.isfinite(raw)] < 0):
        raise ValueError("Negative normalized distances")
    tip_jump = np.linalg.norm(current[:, :, 1:3] - previous[:, :, 1:3], axis=-1)
    target_jump = np.linalg.norm(current[:, :, 3:5] - previous[:, :, 3:5], axis=-1)
    # Express the 960x540 reference threshold in the current video's pixels.
    limit = jump_px * np.hypot(*size) / np.hypot(960, 540)
    reject = (tip_jump > limit) | (target_jump > limit)
    reject |= ~np.isfinite(current[:, :, 1:]).all(axis=-1)
    screened = raw.copy()
    screened[reject] = np.nan
    return raw, screened


def video_path(args, ep, batch_info):
    root = args.data / ep["batch"] / "dvrk_wound_closure"
    batch = ep["batch"]
    if batch not in batch_info:
        batch_info[batch] = read_json(root / "meta/info.json")
    info = batch_info[batch]
    index = ep["episode_index"]
    return root / info["video_path"].format(
        episode_chunk=index // info["chunks_size"], episode_index=index, video_key=VIEW
    )


class DistanceDetector:
    """Adapt the V3 audit detector to the shared sampled-video reader."""

    def __init__(self, detector):
        from audit_hmm20_thread_video import VALUE_FIELDS
        self.detector = detector
        self.size = detector.size
        self.distance_index = VALUE_FIELDS.index("distance_norm")

    def predict(self, images, original_size):
        values, scores = self.detector.predict(images, original_size)
        return values[:, :, self.distance_index], scores.max(axis=-1)


def load_routes(args, episodes, run):
    routes = {}
    for key, ep in episodes.items():
        with np.load(args.hmm / f"{key}.npz") as saved:
            prob, mode = saved["probability"], saved["mode"]
        if (prob.shape != (ep["frames"],) or mode.shape != prob.shape or
                not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)) or
                not np.isin(mode, [0, 1]).all()):
            raise ValueError(f"Invalid HMM7 route: {key}")
        if (ep["split"] == "train") != (key in run["train_episodes"]):
            raise ValueError(f"Training split mismatch: {key}")
        routes[key] = prob, mode
    return routes


def train_geometry(args, episodes, routes):
    train = [ep for ep in episodes.values() if ep["split"] == "train"]
    cache = args.out / "train_cache"
    cache.mkdir(exist_ok=True)
    weights_id = tuple(
        hashlib.sha256(path.read_bytes()).hexdigest() for path in (args.weights, args.gripper)
    )
    detector = None
    batches = {}
    all_distance, all_prob = [], []
    for i, ep in enumerate(train, 1):
        key = ep["key"]
        stride = max(args.stride, math.ceil((ep["frames"] - 1) / args.train_pairs))
        path = video_path(args, ep, batches)
        stamp = path.stat()
        signature = (2, weights_id, str(path.resolve()), stamp.st_size, stamp.st_mtime_ns,
                     ep["frames"], ep["fps"], stride)
        token = hashlib.sha256(repr(signature).encode()).hexdigest()[:16]
        stored = cache / f"{key}_{token}.npz"
        if stored.is_file():
            with np.load(stored) as data:
                frames, raw = data["frames"], data["raw"]
            print(f"Train {i}/{len(train)} {key}: cached", flush=True)
        else:
            if detector is None:
                if not which("ffmpeg") or not which("ffprobe"):
                    raise RuntimeError("ffmpeg and ffprobe must be on PATH in outline1-sb2")
                import torch
                from audit_hmm20_thread_video import VideoDetector
                torch.set_num_threads(args.threads)
                detector = DistanceDetector(VideoDetector(SimpleNamespace(weights=args.weights, gripper=args.gripper)))
            from pickup_geometry_compare import infer_video

            count = len(range(1, ep["frames"], stride))
            if count == 0:
                continue
            print(f"Train {i}/{len(train)} {key}: {count} sampled frames", flush=True)
            sampling = SimpleNamespace(stride=stride, batch=args.batch)
            frames, raw, _ = infer_video(sampling, detector, ep, 1, ep["frames"], path)
            stage = stored.with_suffix(".tmp.npz")
            np.savez_compressed(stage, frames=frames, raw=raw)
            stage.replace(stored)
        if raw.shape != (len(frames), 2):
            raise ValueError(f"Invalid cached or sampled distances: {key}")
        all_distance.append(raw)
        all_prob.append(routes[key][0][frames])
    if not all_distance:
        raise ValueError("No sampled training frames")
    return fit_emission(np.concatenate(all_distance), np.concatenate(all_prob))


def fit_emission(raw, prob):
    geometry = []
    for i, arm in enumerate(ARMS):
        valid = np.isfinite(raw[:, i])
        x = raw[valid, i].astype(np.float64)
        p = prob[valid]
        weights = np.column_stack((1 - p, p))
        count = weights.sum(axis=0)
        if len(x) < 20 or np.any(count < 5):
            raise ValueError(f"Insufficient training observations for the {arm} distance emission")
        center = np.median(x)
        scale = max(np.percentile(x, 75) - np.percentile(x, 25), 1e-6)
        z = np.clip((x - center) / scale, -12, 12)
        mean = weights.T @ z / count
        variance = np.maximum(np.sum(weights * (z[:, None] - mean)**2, axis=0) / count, .12)
        geometry.append(dict(arm=arm, center=float(center), scale=float(scale),
                             mean=mean.tolist(), variance=variance.tolist(), n=len(x),
                             effective_frames=count.tolist()))
    return geometry


def visual_likelihood(distance, geometry):
    log_factors = np.zeros((len(distance), 2), dtype=np.float64)
    count = np.isfinite(distance).sum(axis=1)
    for arm, params in enumerate(geometry):
        has_distance = np.isfinite(distance[:, arm])
        x = distance[has_distance, arm]
        z = np.clip((x - params["center"]) / params["scale"], -12, 12)
        mean, variance = np.asarray(params["mean"]), np.asarray(params["variance"])
        log_factors[has_distance] += -.5 * ((z[:, None] - mean)**2 / variance + np.log(variance))
    log_factors /= np.maximum(count, 1)[:, None]
    return np.exp(log_factors - log_factors.max(axis=1, keepdims=True))


def replay_hmm7(args, ep, run, baseline):
    from hmm import decode, emissions, forward, observations

    key = ep["key"]
    with np.load(args.prepared / f"{key}.npz") as saved:
        obs, names = observations(saved["state"], ep["fps"], "hmm7")
    if list(names) != run["features"]:
        raise ValueError(f"Local HMM7 features do not match saved model: {key}")
    model = {k: np.asarray(v) for k, v in run["parameters"].items()}
    obs = np.clip((obs - model["center"]) / model["scale"], -12, 12)
    emission = emissions(obs, model["means"], model["var"])
    initial, transition = model["initial"], model["transition"]
    decode_args = run["enter"], run["exit"], run["confirm"]
    p0, mode0 = baseline
    replay = forward(emission, initial, transition)[:, 1]
    if not np.allclose(replay, p0, rtol=1e-5, atol=1e-5):
        raise ValueError(f"HMM7 posterior replay mismatch: {key}")
    if not np.array_equal(decode(replay, *decode_args), mode0):
        raise ValueError(f"HMM7 route replay mismatch: {key}")
    return emission, initial, transition


def compare_episode(args, run, baseline, geometry, values, size, replay):
    from hmm import decode, forward

    emission, initial, transition = replay
    decode_args = run["enter"], run["exit"], run["confirm"]
    p0, mode0 = baseline
    previous = np.concatenate((np.full_like(values[:1], np.nan), values[:-1]))
    raw, screened = distances(previous, values, size, args.jump_px)
    sampled = np.arange(1, len(values), args.stride)
    variants = {"hmm7": (p0, mode0, np.full_like(raw, np.nan))}
    for name, distances0 in zip(METHODS[1:], (raw, screened)):
        distance = np.full_like(distances0, np.nan)
        distance[sampled] = distances0[sampled]
        prob = forward(emission * visual_likelihood(distance, geometry), initial, transition)[:, 1]
        if not np.isfinite(prob).all():
            raise ValueError(f"Non-finite fused HMM posterior: {key} {name}")
        variants[name] = prob, decode(prob, *decode_args), distance
    return variants


def summarize(key, variants, start, stop):
    baseline = variants["hmm7"][1][start:stop]
    rows = []
    for method, (_, mode, distance) in variants.items():
        clip = mode[start:stop]
        visible = np.isfinite(distance[start:stop])
        rows.append(dict(episode=key, method=method, start=start, end_exclusive=stop,
                         frames=len(clip), left_distance=int(visible[:, 0].sum()),
                         right_distance=int(visible[:, 1].sum()), any_distance=int(visible.any(1).sum()),
                         fine_frames=int(np.sum(clip == 1)), switches=int(np.count_nonzero(np.diff(clip))),
                         changed_vs_hmm7=int(np.count_nonzero(clip != baseline))))
    return rows


def boundary_scores(reference, routes, out):
    rows = []
    seen = set()
    with reference.open(encoding="utf-8-sig", newline="") as handle:
        for line in csv.DictReader(handle):
            if not line["fine_lo"].strip() and not line["fine_hi"].strip():
                continue
            key = line["episode"]
            start, end, lo, hi = (int(line[k]) for k in ("start", "end_exclusive", "fine_lo", "fine_hi"))
            rec = routes[key]
            signature = key, start, end
            if signature in seen or not 0 <= start <= lo <= hi < end <= len(rec["hmm7"][1]):
                raise ValueError(f"Invalid or duplicated boundary reference: {signature}")
            seen.add(signature)
            for method, (_, mode, _) in rec.items():
                first = np.flatnonzero(mode[start:end] == 1)
                frame = start + int(first[0]) if len(first) else None
                err = None if frame is None else frame - min(max(frame, lo), hi)
                status = "missing" if err is None else "early" if err < 0 else "late" if err > 0 else "hit"
                rows.append(dict(episode=key, method=method, start=start, end_exclusive=end,
                                 fine_lo=lo, fine_hi=hi, first_fine=frame, status=status, signed_frames=err))
    if not rows:
        raise ValueError("Reference CSV has no completed intervals")
    write_csv(out / "boundary_scores.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=HERE / "prepared_expanded")
    parser.add_argument("--hmm", type=Path, default=HERE / "hmm7_expanded")
    parser.add_argument("--data", type=Path, default=HERE.parents[1] / "data")
    parser.add_argument("--dev-csv", type=Path, default=HERE / "hmm20_thread_video_audit")
    parser.add_argument("--weights", type=Path, default=HERE / "hmm20_thread_model_v3/best.pt")
    parser.add_argument("--gripper", type=Path, default=HERE / "geometry_keypoint_run/best.pt")
    parser.add_argument("--out", type=Path, default=HERE / "hmm7_thread_distance_compare")
    parser.add_argument("--stride", type=int, default=3, help="Evaluate one visual observation every N original frames")
    parser.add_argument("--train-pairs", type=int, default=160)
    parser.add_argument("--jump-px", type=float, default=60)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--reference", type=Path, help="Optional reviewed dev fine intervals in CSV")
    args = parser.parse_args()
    if (args.stride < 2 or min(args.batch, args.threads, args.train_pairs) < 1 or
            not np.isfinite(args.jump_px) or args.jump_px <= 0):
        parser.error("Stride must be at least 2; other numeric options must be positive.")
    catalog = read_json(args.prepared / "episodes.json")
    run = read_json(args.hmm / "hmm.json")
    if run["variant"] != "hmm7" or run["data_catalog"] != catalog:
        raise ValueError("Prepared catalog must match the existing HMM7 training run")
    episodes = {ep["key"]: ep for ep in catalog["episodes"] if ep["split"] in ("train", "dev")}
    dev = [ep for ep in episodes.values() if ep["split"] == "dev"]
    if not dev or set(run["train_episodes"]) != {k for k, ep in episodes.items() if ep["split"] == "train"}:
        raise ValueError("Expected matching nonempty train and dev splits")
    if not run["train_episodes"]:
        raise ValueError("No HMM7 training episodes")
    routes = load_routes(args, episodes, run)
    dev_data = {ep["key"]: load_dev_csv(args.dev_csv / f"{ep['key']}.csv", ep["key"], ep["frames"])
                for ep in dev}
    replays = {ep["key"]: replay_hmm7(args, ep, run, routes[ep["key"]]) for ep in dev}
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Reusing {len(dev)} dev CSVs; fitting from up to {args.train_pairs} frames per train episode.", flush=True)
    geometry = train_geometry(args, episodes, routes)
    (args.out / "settings.json").write_text(json.dumps(dict(
        stride=args.stride, train_pairs=args.train_pairs, jump_px_at_960x540=args.jump_px,
        training_episodes=run["train_episodes"], shared_raw_emission=geometry,
    ), indent=2), encoding="utf-8")
    rows, all_dev = [], {}
    for ep in dev:
        key = ep["key"]
        variants = compare_episode(args, run, routes[key], geometry, *dev_data[key], replays[key])
        all_dev[key] = variants
        rows.extend(summarize(key, variants, 0, ep["frames"]))
        arrays = {}
        for method, (prob, mode, distance) in variants.items():
            arrays.update({f"{method}_probability": prob, f"{method}_mode": mode,
                           f"{method}_distance": distance})
        stage = args.out / f"{key}.tmp.npz"
        np.savez_compressed(stage, **arrays)
        stage.replace(args.out / f"{key}.npz")
        counts = [np.isfinite(variants[m][2]).any(1).sum() for m in METHODS[1:]]
        print(f"Compared {key}: {ep['frames']:,} frames, any-distance raw={counts[0]:,} screened={counts[1]:,}", flush=True)
    write_csv(args.out / "episode_summary.csv", rows)
    if args.reference:
        boundary_scores(args.reference, all_dev, args.out)
    print(f"Summary: {args.out / 'episode_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
