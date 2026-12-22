"""SutureBot2 full-episode Outline HMM20. Run inventory, detect, or fit."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GEOMETRY = (0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 13, 14)
PIXEL_FIELDS = ("tip_x", "tip_y", "target_x", "target_y", "tool_angle", "object_angle")
TARGET_FIELDS = ("episode", "frame", "arm", "view_width", "view_height",
                 *PIXEL_FIELDS, "angle_period")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_csv(path, fields, rows):
    temporary = path.with_suffix(".csv.part")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def selected_batches(catalog):
    batches = defaultdict(dict)
    for ep in catalog["episodes"]:
        batches[ep["batch"]][ep["episode_index"]] = ep
    return batches


def inventory(data, catalog, out):
    actions, availability = [], []
    for batch, by_index in selected_batches(catalog).items():
        folder = data / batch / "dvrk_wound_closure"
        by_split = defaultdict(list)
        for ep in by_index.values():
            by_split[ep["split"]].append(ep)
        action_file, point_file = folder / "labels.jsonl", folder / "point_labels.jsonl"
        points = defaultdict(Counter)
        if point_file.is_file():
            for row in read_jsonl(point_file):
                index = row.get("episode_index")
                if index not in by_index:
                    continue
                for name in ("insertion_tracks", "exit_tracks"):
                    track = row.get(name)
                    if isinstance(track, list):
                        points[index][name] += sum(
                            isinstance(pair, list) and len(pair) == 2 and
                            all(isinstance(v, (int, float)) and np.isfinite(v) for v in pair)
                            for pair in track
                        )
        action_counts = defaultdict(Counter)
        if action_file.is_file():
            for row in read_jsonl(action_file):
                ep = by_index.get(row.get("episode_index"))
                if ep and isinstance(row.get("label"), str):
                    action_counts[ep["split"]][row["label"]] += 1
        for split, episodes in by_split.items():
            availability.append(dict(
                batch=batch, split=split, episodes=len(episodes),
                frames=sum(ep["frames"] for ep in episodes),
                action_file=int(action_file.is_file()), point_file=int(point_file.is_file()),
                insertion_point_records=sum(points[ep["episode_index"]]["insertion_tracks"] for ep in episodes),
                exit_point_records=sum(points[ep["episode_index"]]["exit_tracks"] for ep in episodes),
                point_episodes=sum(bool(sum(points[ep["episode_index"]].values())) for ep in episodes),
            ))
            actions.extend(dict(batch=batch, split=split, action=label, segments=count)
                           for label, count in action_counts[split].most_common())
    if not availability:
        raise ValueError("Empty prepared catalog.")
    write_csv(out / "annotation_inventory.csv", list(availability[0]), availability)
    write_csv(out / "action_inventory.csv", ("batch", "split", "action", "segments"), actions)
    for row in availability:
        print(f"{row['batch']} {row['split']}: {row['episodes']} episodes, "
              f"{row['point_episodes']} with insertion/exit point records", flush=True)


def candidate_predictions(args, catalog):
    """Export candidates on original frames, with no task annotation input."""
    import torch
    from full_geometry_compare import full_episodes
    from pickup_geometry_compare import Detector, infer_video
    from train_needle_v2 import NEEDLE, POINTS, decode, features

    gripper_indices = [POINTS.index(name) for name in ("left_tip", "left_base", "right_tip", "right_base")]

    class CandidateDetector(Detector):
        def predict(self, images, original_size):
            self.original_size = original_size
            with torch.inference_mode():
                inputs = torch.as_tensor(np.stack(images), device=self.device)
                inputs = inputs.permute(0, 3, 1, 2).float() / 255.0
                sizes = torch.tensor(original_size, device=self.device).repeat(len(images), 1)
                grip, grip_score = decode(self.gripper(inputs), sizes)
                needle, needle_score = decode(self.head(features(self.backbone, inputs)), sizes)
            points = torch.cat((grip[:, gripper_indices], needle), dim=1)
            scores = torch.cat((grip_score[:, gripper_indices], needle_score), dim=1)
            return points.cpu().numpy(), scores.cpu().numpy()

    clips = full_episodes(catalog, args.data, {ep["split"] for ep in catalog["episodes"]})
    args.stride = 1
    detector = CandidateDetector(args)
    cache = args.out / "candidates"
    cache.mkdir(exist_ok=True)
    weights = [hashlib.sha256(path.read_bytes()).hexdigest() for path in (args.gripper, args.needle)]
    for i, (key, (ep, start, stop, _, video)) in enumerate(clips.items(), 1):
        source = video.stat()
        identity = repr((1, weights, source.st_size, source.st_mtime_ns, ep["frames"], ep["fps"]))
        file_id = hashlib.sha256(identity.encode()).hexdigest()[:16]
        path = cache / f"{key}_{file_id}.npz"
        if path.exists():
            print(f"[{i}/{len(clips)}] {key} cached", flush=True)
            continue
        print(f"[{i}/{len(clips)}] {key}: {stop} original frames", flush=True)
        frames, points, scores = infer_video(args, detector, ep, start, stop, video)
        if (points.shape != (stop, 6, 2) or scores.shape != (stop, 6) or
                not np.isfinite(points).all() or not np.isfinite(scores).all()):
            raise ValueError(f"Unexpected candidate arrays: {key}")
        partial = path.with_suffix(".part.npz")
        np.savez_compressed(partial, frame=frames, points=points, scores=scores,
                            image_size=detector.original_size,
                            names=("left_tip", "left_base", "right_tip", "right_base", *NEEDLE))
        partial.replace(path)


def load_targets(folder, ep, arms):
    """Load output from an automatic per-arm target provider for one episode."""
    path = folder / (ep["key"] + ".csv")
    arrays = {arm: np.full((ep["frames"], len(PIXEL_FIELDS) + 2), np.nan) for arm in arms}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not set(TARGET_FIELDS).issubset(rows.fieldnames or []):
            raise ValueError(f"Wrong automatic-target file schema: {path}")
        seen = set()
        for row in rows:
            frame, arm = int(row["frame"]), row["arm"]
            key = (frame, arm)
            if (row["episode"] != ep["key"] or not 0 <= frame < ep["frames"] or
                    arm not in arms or key in seen):
                raise ValueError(f"Invalid frame, episode or arm at {path}:{rows.line_num}")
            seen.add(key)
            width, height = float(row["view_width"]), float(row["view_height"])
            values = [float(row[name]) if row[name].strip() else np.nan for name in PIXEL_FIELDS]
            for x, y in (values[:2], values[2:4]):
                if np.isfinite(x) != np.isfinite(y):
                    raise ValueError(f"Coordinates must be paired: {path}:{rows.line_num}")
                if np.isfinite(x) and not (0 <= x < width and 0 <= y < height):
                    raise ValueError(f"Coordinates outside image: {path}:{rows.line_num}")
            if not (np.isfinite([width, height]).all() and width > 0 and height > 0):
                raise ValueError(f"Invalid image dimensions: {path}:{rows.line_num}")
            if any(np.isinf(values)):
                raise ValueError(f"Infinite target value: {path}:{rows.line_num}")
            angle_period = {"axis": np.pi, "directed": 2 * np.pi, "": np.nan}.get(row["angle_period"].strip())
            if angle_period is None or (np.isfinite(values[4:]).all() and not np.isfinite(angle_period)):
                raise ValueError(f"Use axis or directed for a valid relative angle: {path}:{rows.line_num}")
            arrays[arm][frame] = (*values, np.hypot(width, height), angle_period)
    return arrays


def geometry_columns(landmarks, jaw_rate, dt, window):
    from suturebot_hmm20 import derivative, trailing_mean

    ux, uy, tx, ty, tool, obj, scale, period = landmarks.T
    rx, ry = (ux - tx) / scale, (uy - ty) / scale
    distance = np.hypot(rx, ry)
    theta = tool - obj
    encoded = theta * (2 * np.pi / period)
    comparable = period[1:] == period[:-1]
    step_period = np.where(comparable, period[1:], np.nan)
    delta = np.diff(theta)
    wrapped_delta = (delta + step_period / 2) % step_period - step_period / 2
    angular_rate = np.r_[np.nan, wrapped_delta / dt]
    rx_rate, ry_rate = derivative(rx, dt), derivative(ry, dt)
    starts = np.maximum(0, np.arange(len(rx)) - window)
    weight = 1 / (1 + distance)
    history = [trailing_mean(value, starts) for value in
               (weight, weight * np.hypot(rx_rate, ry_rate),
                weight * np.abs(angular_rate), weight * np.abs(jaw_rate))]
    return np.column_stack((rx, ry, distance, np.cos(encoded), np.sin(encoded),
                            rx_rate, ry_rate, derivative(distance, dt), angular_rate, *history))


def episode_features(args, ep):
    from hmm import ARMS, FEATURES, STATE_ONLY, observations

    with np.load(args.prepared / (ep["key"] + ".npz")) as record:
        state = record["state"]
    if state.shape != (ep["frames"], 16) or len(state) < 3:
        raise ValueError(f"Expected synchronized full-episode state: {ep['key']}")
    baseline, _ = observations(state, ep["fps"], "hmm7")
    target = load_targets(args.targets, ep, ARMS)
    dt = np.diff(np.rint(np.arange(len(state)) * (1e9 / ep["fps"]))) * 1e-9
    output = np.full((len(state), len(ARMS) * len(FEATURES)), np.nan)
    for i, arm in enumerate(ARMS):
        arm_features = output[:, i * len(FEATURES):(i + 1) * len(FEATURES)]
        kinematics = baseline[:, i * len(STATE_ONLY):(i + 1) * len(STATE_ONLY)]
        arm_features[:, STATE_ONLY] = kinematics
        arm_features[:, GEOMETRY] = geometry_columns(target[arm], kinematics[:, 1], dt, 12)
    return output


def fit_full(args, catalog):
    from hmm import ARMS, FEATURES, decode, emissions, fit, forward, segment_rows

    entries = catalog["episodes"]
    absent = [ep["key"] for ep in entries if not (args.targets / (ep["key"] + ".csv")).is_file()]
    if absent:
        raise SystemExit(f"Missing automatic target files for {len(absent)} episodes. First: {absent[0]}")
    names = [f"{arm}_{feature}" for arm in ARMS for feature in FEATURES]
    train = [ep for ep in entries if ep["split"] == "train"]
    matrices = []
    for ep in train:
        matrices.append(episode_features(args, ep))
        print(f"Features {ep['key']}: {ep['frames']} frames", flush=True)
    counts = sum((np.isfinite(matrix).sum(axis=0) for matrix in matrices), np.zeros(len(names), dtype=int))
    write_csv(args.out / "training_coverage.csv", ("feature", "finite_frames"),
              (dict(feature=name, finite_frames=count) for name, count in zip(names, counts)))
    if np.any(counts < 2):
        raise SystemExit("Cannot fit 40 dimensions. Insufficient training observations: " +
                         ", ".join(name for name, count in zip(names, counts) if count < 2))
    print("Fitting original two-state Gaussian HMM on 40 columns (18 EM iterations).", flush=True)
    model = fit(matrices, 18, [11, 31])
    del matrices
    segments, report = [], []
    for ep in entries:
        x = episode_features(args, ep)
        z = np.clip((x - model["center"]) / model["scale"], -12, 12)
        prob = forward(emissions(z, model["means"], model["var"]),
                       model["initial"], model["transition"])[:, 1]
        if not np.isfinite(prob).all():
            raise ValueError(f"Invalid posterior: {ep['key']}")
        mode = decode(prob, 0.70, 0.30, 3)
        result = args.out / (ep["key"] + ".npz")
        temporary = result.with_suffix(".part.npz")
        np.savez_compressed(temporary, probability=prob, mode=mode)
        temporary.replace(result)
        for start, end, state in segment_rows(mode):
            segments.append(dict(episode=ep["key"], split=ep["split"],
                                 first_frame=start, last_frame_inclusive=end, hmm_mode=state))
        report.extend(dict(episode=ep["key"], split=ep["split"], feature=name,
                           finite_frames=count, total_frames=len(x))
                      for name, count in zip(names, np.isfinite(x).sum(axis=0)))
        print(f"HMM20 {ep['key']}: {len(mode)} frames", flush=True)
    write_csv(args.out / "segments.csv", list(segments[0]), segments)
    write_csv(args.out / "feature_coverage.csv", list(report[0]), report)
    run = dict(variant="hmm20", features=names, train_episodes=[ep["key"] for ep in train],
               data_catalog=catalog, enter=0.70, exit=0.30, confirm=3, iterations=18,
               parameters={k: v.tolist() for k, v in model.items()})
    temporary = args.out / "hmm.json.part"
    temporary.write_text(json.dumps(run, indent=2), encoding="utf-8")
    temporary.replace(args.out / "hmm.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inventory", "detect", "fit"))
    parser.add_argument("--prepared", type=Path, default=HERE / "prepared_expanded")
    parser.add_argument("--data", type=Path, default=HERE.parents[1] / "data")
    parser.add_argument("--out", type=Path, default=HERE / "hmm20_original")
    parser.add_argument("--targets", type=Path, default=HERE / "hmm20_automatic_targets")
    parser.add_argument("--gripper", type=Path, default=HERE / "geometry_keypoint_run" / "best.pt")
    parser.add_argument("--needle", type=Path, default=HERE / "geometry_needle_v2" / "best.pt")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    catalog = read_json(args.prepared / "episodes.json")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "inventory":
        inventory(args.data, catalog, args.out)
    elif args.command == "detect":
        candidate_predictions(args, catalog)
    else:
        fit_full(args, catalog)
    print(f"Output: {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
