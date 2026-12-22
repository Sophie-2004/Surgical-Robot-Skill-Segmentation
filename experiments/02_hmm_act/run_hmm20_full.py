"""Run the full SutureBot2 Outline HMM20 and matched offline ACT comparison."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from shutil import copy2, which

import numpy as np

HERE = Path(__file__).resolve().parent
GEOMETRY = (0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 13, 14)
FEATURES = (
    "rx", "ry", "distance", "cos_angle", "sin_angle", "jaw", "jaw_rate",
    "rx_rate", "ry_rate", "distance_rate", "angle_rate", "near", "near_position_rate",
    "near_angle_rate", "near_jaw_rate", "speed", "turn", "path_length",
    "net_displacement", "path_reversal",
)
STATE = (5, 6, 15, 16, 17, 18, 19)
VIS_FIELDS = ("target_x", "target_y", "target_axis_deg", "axis_vector_norm",
              "tip_x", "tip_y", "tip_peak", "base_x", "base_y", "base_peak",
              "distance_norm", "axis_difference_deg")
KINDS = {"none": 0, "thread": 1, "tail": 2, "loop": 3, "needle": 4}
ARMS = ("left", "right")
VERSION = 1


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump_json(path, content):
    stage = path.with_suffix(".part")
    stage.write_text(json.dumps(content, indent=2), encoding="utf-8")
    stage.replace(path)


def write_csv(path, rows):
    if not rows:
        return
    temp = path.with_suffix(".part")
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def save_npz(path, **arrays):
    temp = path.with_suffix(".part.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stamp(path):
    s = path.stat()
    return [str(path.resolve()), s.st_size, s.st_mtime_ns]


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def read_dev(path, key, total, frames):
    result = np.full((len(frames), 2, len(VIS_FIELDS)), np.nan, np.float32)
    kind = np.zeros((len(frames), 2), np.int16)
    seen = np.zeros((len(frames), 2), bool)
    lookup = dict(zip(frames.tolist(), range(len(frames))))
    size = None
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            frame = int(row["frame"])
            if row["episode"] != key or not 0 <= frame < total:
                raise ValueError(f"Invalid episode or frame: {path}")
            i = lookup.get(frame)
            if i is None:
                continue
            a = ARMS.index(row["arm"])
            dimensions = int(row["view_width"]), int(row["view_height"])
            if size is None:
                size = dimensions
            if seen[i, a] or size != dimensions:
                raise ValueError(f"Inconsistent V3 CSV: {path}")
            seen[i, a] = True
            result[i, a] = [float(row[name]) if row[name] else np.nan for name in VIS_FIELDS]
            kind[i, a] = KINDS[row["target_kind"]]
    if not seen.all():
        raise ValueError(f"V3 CSV missing expected frames: {path}")
    return result, kind, size


class NeedleDetector:
    def __init__(self, path):
        import torch
        from train_needle_v2 import HEIGHT, NEEDLE, WIDTH, NeedleHead, prepare_backbone

        self.size = WIDTH, HEIGHT
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if tuple(saved["input_size"]) != self.size or tuple(saved["points"]) != NEEDLE:
            raise ValueError(f"Unexpected needle checkpoint: {path}")
        self.backbone = prepare_backbone(pretrained=False).eval()
        self.backbone.load_state_dict(saved["backbone"])
        self.head = NeedleHead().eval()
        self.head.load_state_dict(saved["head"])

    def predict(self, images, size):
        import torch
        from train_needle_v2 import decode, features

        with torch.inference_mode():
            x = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255
            s = torch.tensor(size).repeat(len(x), 1)
            points, confidence = decode(self.head(features(self.backbone, x)), s)
        return points.cpu().numpy(), confidence.cpu().numpy()


class Extractor:
    """Reuse the local video reader and run only the detectors missing from cache."""

    def __init__(self, args):
        self.args = args
        self.thread = None
        self.needle = None

    def read(self, video, ep, needs_thread, needs_needle):
        import torch
        from pickup_geometry_compare import infer_video

        torch.set_num_threads(self.args.threads)
        if needs_thread and self.thread is None:
            from audit_hmm20_thread_video import VideoDetector
            self.thread = VideoDetector(self.args)
        if needs_needle and self.needle is None:
            self.needle = NeedleDetector(self.args.needle)
        return infer_video(
            self.args, BatchDetector(self.thread if needs_thread else None,
                                     self.needle if needs_needle else None),
            ep, 0, ep["frames"], video,
        )


class BatchDetector:
    def __init__(self, thread, needle):
        self.thread = thread
        self.needle = needle
        self.size = (thread or needle).size
        if thread and needle and thread.size != needle.size:
            raise ValueError("Needle and V3 detectors use different image sizes")

    def predict(self, images, dimensions):
        self.dimensions = dimensions
        n = len(images)
        out = np.full((n, 2, len(VIS_FIELDS) + 3), np.nan, np.float32)
        kinds = np.zeros((n, 2), np.int16)
        if self.thread:
            from audit_hmm20_thread_video import CLASSES, VALUE_FIELDS

            values, score = self.thread.predict(images, dimensions)
            picks = [VALUE_FIELDS.index(name) for name in VIS_FIELDS]
            out[:, :, :len(VIS_FIELDS)] = values[:, :, picks]
            kinds = np.asarray([KINDS[k] for k in CLASSES], dtype=np.int16)[score.argmax(2)]
        if self.needle:
            points, confidence = self.needle.predict(images, dimensions)
            out[:, :, len(VIS_FIELDS):] = np.concatenate((points, confidence[..., None]), axis=2)
        # The shared reader returns these streams as two arrays.
        return out, np.column_stack((kinds, np.tile(dimensions, (n, 1))))


def old_needle_cache(args, ep, video, frames, weights):
    source = video.stat()
    key = repr((1, [weights["gripper"], weights["needle"]], source.st_size,
                source.st_mtime_ns, ep["frames"], ep["fps"]))
    file_id = hashlib.sha256(key.encode()).hexdigest()[:16]
    path = args.needle_cache / f"{ep['key']}_{file_id}.npz"
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        names = data["names"].tolist()
        if not np.array_equal(data["frame"], np.arange(ep["frames"])) or names[-2:] != ["needle_tip", "needle_axis"]:
            raise ValueError(f"Needle cache does not align: {path}")
        return data["points"][frames, -2:], data["scores"][frames, -2:], tuple(data["image_size"])


def select_targets(thread, kinds, needle, scores, size, threshold, jump_px):
    # Coordinates in the endoscope image. Both needle and thread axes are unsigned.
    target = thread[:, :, :2].copy()
    angle = np.deg2rad(thread[:, :, 2]).copy()
    angle[~(thread[:, :, 3] > 1e-6)] = np.nan
    tip, base = thread[:, :, 4:6], thread[:, :, 7:9]
    needle_tip = needle[:, 0, :]
    needle_axis = needle[:, 1, :] - needle_tip
    needle_angle = np.arctan2(needle_axis[:, 1], needle_axis[:, 0])
    needle_angle[(scores[:, 1] < threshold) | (np.linalg.norm(needle_axis, axis=1) <= 1e-6)] = np.nan
    has_needle = (scores[:, 0] >= threshold) & np.isfinite(needle_tip).all(1)
    has_thread = (kinds != 0) & np.isfinite(target).all(2)
    near_needle = np.linalg.norm(tip - needle_tip[:, None], axis=2)
    near_thread = np.linalg.norm(tip - target, axis=2)
    choose_needle = has_needle[:, None] & (~has_thread | (near_needle < near_thread))
    target = np.where(choose_needle[:, :, None], needle_tip[:, None, :], target)
    angle = np.where(choose_needle, needle_angle[:, None], angle)
    chosen = np.where(choose_needle, KINDS["needle"], kinds)
    has_target = ((has_thread | choose_needle) & np.isfinite(tip).all(2))
    tool = tip - base
    tool_angle = np.arctan2(tool[:, :, 1], tool[:, :, 0])
    tool_angle[np.linalg.norm(tool, axis=2) <= 1e-6] = np.nan
    # Detect jumps only against the preceding sample. Do not differentiate across target changes.
    same = (chosen[1:] == chosen[:-1]) & has_target[1:] & has_target[:-1]
    limit = jump_px * np.hypot(*size) / np.hypot(960, 540)
    tip_jump = np.linalg.norm(np.diff(tip, axis=0), axis=2) > limit
    target_jump = np.linalg.norm(np.diff(target, axis=0), axis=2) > limit
    has_target[1:] &= ~(tip_jump | (same & target_jump))
    chosen[~has_target] = 0
    shape = (*tip.shape[:2], 8)
    landmarks = np.full(shape, np.nan, dtype=np.float64)
    landmarks[:, :, :2] = tip
    landmarks[:, :, 2:4] = target
    landmarks[:, :, 4] = tool_angle
    landmarks[:, :, 5] = angle
    landmarks[:, :, 6] = np.hypot(*size)
    landmarks[:, :, 7] = np.pi
    landmarks[~has_target] = np.nan
    return landmarks, chosen


def get_landmarks(args, ep, video, weights, extractor):
    key = ep["key"]
    path = args.dev_csv / f"{key}.csv"
    dev = path if ep["split"] == "dev" and path.is_file() else None
    frames = np.arange(0, ep["frames"], args.stride)
    token = digest([VERSION, ep, weights, stamp(video), stamp(dev) if dev else None,
                    args.stride, args.needle_confidence, args.jump_px])
    cached = args.out / "visual_cache" / f"{key}_{token[:16]}.npz"
    if cached.is_file():
        with np.load(cached) as data:
            if not np.array_equal(data["frames"], frames):
                raise ValueError(f"Cached frames differ for {key}")
            return token, frames, data["landmarks"], data["target_kind"]
    known_needle = old_needle_cache(args, ep, video, frames, weights)
    found = None
    print(f"{key} {ep['split']}: {len(frames):,} frames | V3 {'CSV' if dev else 'infer'} | "
          f"needle {'cache' if known_needle else 'infer'}", flush=True)
    if dev is None or known_needle is None:
        actual, found, info = extractor.read(video, ep, not dev, known_needle is None)
        if not np.array_equal(actual, frames) or np.any(info[:, 2:] != info[0, 2:]):
            raise ValueError(f"Decoded frame indices or dimensions differ for {key}")
        inferred_size = tuple(info[0, 2:])
    if dev:
        thread, kinds, size = read_dev(dev, key, ep["frames"], frames)
    else:
        thread, kinds, size = found[:, :, :len(VIS_FIELDS)], info[:, :2], inferred_size
    if known_needle:
        needle, scores, needle_size = known_needle
    else:
        needle, scores, needle_size = found[:, :, len(VIS_FIELDS):len(VIS_FIELDS)+2], found[:, :, -1], inferred_size
    if tuple(size) != tuple(needle_size) or needle.shape != (len(frames), 2, 2):
        raise ValueError(f"Needle and thread coordinates disagree: {key}")
    landmarks, chosen = select_targets(thread, kinds, needle, scores, size,
                                       args.needle_confidence, args.jump_px)
    save_npz(cached, frames=frames, landmarks=landmarks, target_kind=chosen)
    return token, frames, landmarks, chosen


def arm_geometry(landmarks, kind, jaw_rate, frames, fps, stride):
    from hmm20_original import geometry_columns

    new_segment = np.r_[True, kind[1:] != kind[:-1]]
    boundaries = np.r_[np.flatnonzero(new_segment), len(kind)]
    out = np.full((len(kind), len(GEOMETRY)), np.nan)
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        if kind[a] != 0:
            ticks = np.rint(frames[a:b] * (1e9 / fps))
            out[a:b] = geometry_columns(landmarks[a:b], jaw_rate[a:b], np.diff(ticks) * 1e-9,
                                        12 // stride)
    return out


def make_features(args, ep, frames, landmarks, kind):
    from hmm import observations

    with np.load(args.prepared / f"{ep['key']}.npz") as record:
        x, _ = observations(record["state"], ep["fps"], "hmm7")
    if x.shape != (ep["frames"], 14):
        raise ValueError(f"HMM7 must have seven state dimensions per arm: {ep['key']}")
    features = np.full((len(x), 40), np.nan, np.float32)
    for arm in range(2):
        baseline = x[:, arm*7:(arm+1)*7]
        out = features[:, arm*20:(arm+1)*20]
        out[:, STATE] = baseline
        # The physical jaw derivative stays on the original frame clock.
        out[np.ix_(frames, GEOMETRY)] = arm_geometry(
            landmarks[:, arm], kind[:, arm], baseline[frames, 1], frames, ep["fps"], args.stride
        )
    return features


def fit_and_compare(args, catalog, hmm7):
    from full_geometry_compare import full_episodes
    from hmm import ARMS as MODEL_ARMS, FEATURES as MODEL_FEATURES
    from hmm import STATE_ONLY, decode, emissions, fit, forward, segment_rows
    import hmm20_original

    if not callable(hmm20_original.geometry_columns):
        raise ValueError("The original HMM20 geometry function is missing")
    if (tuple(MODEL_FEATURES), tuple(STATE_ONLY), len(MODEL_ARMS)) != (FEATURES, STATE, 2):
        raise ValueError("Local hmm.py does not match the original 20-column Outline definition")
    if tuple(MODEL_ARMS) not in (("psm1", "psm2"), ARMS):
        raise ValueError(f"Unexpected SutureBot2 arm order: {MODEL_ARMS}")
    splits = {ep["split"] for ep in catalog["episodes"]}
    clips = full_episodes(catalog, args.data, splits)
    train = [ep["key"] for ep in catalog["episodes"] if ep["split"] == "train"]
    if not train or set(train) != set(hmm7["train_episodes"]):
        raise ValueError("HMM7 and HMM20 do not have the same train split")
    for key in clips:
        with np.load(args.hmm7 / f"{key}.npz") as data:
            mode = data["mode"]
        if mode.shape != (clips[key][0]["frames"],) or not np.isin(mode, [0, 1]).all():
            raise ValueError(f"Invalid HMM7 baseline route: {key}")

    if not which("ffmpeg") or not which("ffprobe"):
        raise RuntimeError("ffmpeg and ffprobe must be available in outline1-sb2")
    weights = {name: file_hash(getattr(args, name)) for name in ("gripper", "needle", "weights")}
    features_dir = args.out / "feature_cache"
    features_dir.mkdir(exist_ok=True)
    (args.out / "visual_cache").mkdir(exist_ok=True)
    names = [f"{arm}_{f}" for arm in MODEL_ARMS for f in FEATURES]
    extractor = Extractor(args)
    paths_and_ids, coverage, targets = {}, [], []
    total = sum(len(range(0, e[0]["frames"], args.stride)) for e in clips.values())
    print(f"{len(clips)} whole episodes | {total:,} visual sample slots at stride {args.stride} before cache reuse.", flush=True)
    for key, (ep, _, _, _, video) in clips.items():
        vis_id, frames, landmarks, kind = get_landmarks(args, ep, video, weights, extractor)
        feature_id = digest([VERSION, vis_id, stamp(args.prepared / f"{key}.npz")])
        path = features_dir / f"{key}_{feature_id[:16]}.npz"
        if not path.is_file():
            x = make_features(args, ep, frames, landmarks, kind)
            save_npz(path, features=x, finite=np.isfinite(x).sum(0))
        with np.load(path) as data:
            available = data["finite"]
        coverage.extend(dict(episode=key, split=ep["split"], feature=name,
                             finite_frames=int(n), total_frames=ep["frames"])
                        for name, n in zip(names, available))
        for a, arm in enumerate(ARMS):
            targets.append(dict(episode=key, split=ep["split"], arm=arm, sampled=len(frames),
                                **{label: int(np.sum(kind[:, a] == i)) for label, i in KINDS.items()}))
        paths_and_ids[key] = path, feature_id
        print(f"Features ready: {key}", flush=True)
    write_csv(args.out / "feature_coverage.csv", coverage)
    write_csv(args.out / "target_coverage.csv", targets)
    counts = np.zeros(len(names), dtype=np.int64)
    for key in train:
        with np.load(paths_and_ids[key][0]) as data:
            counts += data["finite"]
    write_csv(args.out / "training_coverage.csv",
              [dict(feature=name, finite_frames=int(n)) for name, n in zip(names, counts)])
    if np.any(counts < 2):
        raise ValueError("Insufficient observed training columns: " +
                         ", ".join(n for n, c in zip(names, counts) if c < 2))
    signature = digest([VERSION, args.iterations, train,
                        [paths_and_ids[k][1] for k in train], file_hash(args.hmm7 / "hmm.json")])
    config_file = args.out / "hmm.json"
    old = load_json(config_file) if config_file.is_file() else {}
    decode_args = hmm7["enter"], hmm7["exit"], hmm7["confirm"]
    if old.get("signature") == signature and old.get("data_catalog") == catalog:
        model = {k: np.asarray(v) for k, v in old["parameters"].items()}
        print("Using existing HMM20 fit.", flush=True)
    else:
        print(f"Fitting two-state Gaussian HMM20 on {len(train)} train episodes, {args.iterations} EM iterations.", flush=True)
        matrices = []
        for key in train:
            with np.load(paths_and_ids[key][0]) as data:
                matrices.append(data["features"])
        model = fit(matrices, args.iterations, [11, 31])
        del matrices
        dump_json(config_file, dict(
            variant="hmm20", signature=signature, features=names, train_episodes=train,
            data_catalog=catalog, enter=decode_args[0], exit=decode_args[1], confirm=decode_args[2],
            iterations=args.iterations, visual_stride=args.stride,
            parameters={k: np.asarray(v).tolist() for k, v in model.items()},
        ))
    report, segments = [], []
    for key, (ep, _, _, _, _) in clips.items():
        with np.load(paths_and_ids[key][0]) as data:
            z = np.clip((data["features"] - model["center"]) / model["scale"], -12, 12)
        prob = forward(emissions(z, model["means"], model["var"]), model["initial"], model["transition"])[:, 1]
        if not np.isfinite(prob).all():
            raise ValueError(f"Invalid HMM20 posterior: {key}")
        mode = decode(prob, *decode_args)
        save_npz(args.out / f"{key}.npz", probability=prob, mode=mode)
        with np.load(args.hmm7 / f"{key}.npz") as data:
            baseline = data["mode"]
        report.append(dict(episode=key, split=ep["split"], frames=len(mode),
                           hmm7_fine=int((baseline == 1).sum()), hmm20_fine=int((mode == 1).sum()),
                           hmm7_switches=int(np.count_nonzero(np.diff(baseline))),
                           hmm20_switches=int(np.count_nonzero(np.diff(mode))),
                           changed_frames=int(np.count_nonzero(baseline != mode))))
        segments.extend(dict(episode=key, split=ep["split"], first_frame=a, last_frame_inclusive=b,
                             hmm_mode=s) for a, b, s in segment_rows(mode))
    write_csv(args.out / "episode_comparison.csv", report)
    write_csv(args.out / "segments.csv", segments)
    print(f"HMM20 routes and comparison: {args.out}", flush=True)


def score_boundaries(args):
    rows = []
    with args.reference.open(encoding="utf-8-sig", newline="") as handle:
        for r in csv.DictReader(handle):
            if not r["fine_lo"].strip() and not r["fine_hi"].strip():
                continue
            key = r["episode"]
            start, stop, lo, hi = [int(r[k]) for k in ("start", "end_exclusive", "fine_lo", "fine_hi")]
            for name, folder in (("hmm7", args.hmm7), ("hmm20", args.out)):
                with np.load(folder / f"{key}.npz") as data:
                    mode = data["mode"]
                if not 0 <= start <= lo <= hi < stop <= len(mode):
                    raise ValueError(f"Invalid boundary reference for {key}: {start}, {stop}, {lo}, {hi}")
                fine = np.flatnonzero(mode[start:stop] == 1)
                at = start + int(fine[0]) if len(fine) else None
                err = at - min(max(at, lo), hi) if at is not None else None
                status = "missing" if err is None else "early" if err < 0 else "late" if err > 0 else "hit"
                rows.append(dict(episode=key, method=name, start=start, end_exclusive=stop, fine_lo=lo,
                                 fine_hi=hi, first_fine=at, status=status, signed_frames=err))
    if not rows:
        raise ValueError("No labeled boundary intervals")
    write_csv(args.out / "boundary_comparison.csv", rows)


def act_comparison(args, catalog):
    import torch

    act_py = HERE / "act.py"
    h7_out = args.out / "act_hmm7"
    h20_out = args.out / "act_hmm20"
    config = dict(chunk=60, seed=0, epochs=args.act_epochs, batch=args.act_batch, lr=1e-4, kl=10)
    if args.act7_dir is None and not (h7_out / "raw.pt").is_file():
        route = file_hash(args.hmm7 / "hmm.json")
        for setting in sorted(HERE.glob("*/run_settings.json")):
            if setting.parent == h7_out or setting.parent == h20_out:
                continue
            details = load_json(setting)
            if (details.get("hmm") != "hmm7" or details.get("data") != catalog
                    or any(details.get(k) != v for k, v in config.items())):
                continue
            baseline = setting.parent
            files = [baseline / f"{name}.pt" for name in ("raw", "coarse", "fine")]
            if not all(path.is_file() for path in files):
                continue
            items = [torch.load(path, map_location="cpu", weights_only=True) for path in files]
            expected_auto = dict(data=catalog, **config)
            if all(item.get("config") == expected_auto and item.get("route_id") == expected_route
                   for item, expected_route in zip(items, (None, route, route))):
                logs = [baseline / f"{name}_training.csv" for name in ("raw", "coarse", "fine")]
                done = True
                for log in logs:
                    if log.is_file():
                        with log.open(encoding="utf-8-sig", newline="") as handle:
                            done &= sum(bool(row.get("dev_first_step_mae"))
                                        for row in csv.DictReader(handle)) >= config["epochs"]
                if done:
                    args.act7_dir = baseline
                    print(f"Matched existing HMM7 ACT: {baseline}", flush=True)
                    break
    if args.act7_dir:
        saved = load_json(args.act7_dir / "run_settings.json")
        if saved["data"] != catalog:
            raise ValueError("The selected HMM7 ACT uses a different dataset")
        config = {k: saved[k] for k in config}
    expected = dict(data=catalog, **config)
    raw = (args.act7_dir or h7_out) / "raw.pt"

    def run(command, hmm, dest, extra):
        commandline = [sys.executable, "-u", str(act_py), command, "--prepared", str(args.prepared),
                       "--hmm", str(hmm), "--out", str(dest), "--threads", str(args.threads)]
        for k, value in config.items():
            commandline.extend((f"--{k}", str(value)))
        subprocess.run([*commandline, *extra], cwd=HERE, check=True)

    for hmm, dest, policies in ((args.hmm7, h7_out, ("raw", "coarse", "fine")),
                                (args.out, h20_out, ("coarse", "fine"))):
        route_id = file_hash(hmm / "hmm.json")
        for policy in policies:
            source = args.act7_dir if args.act7_dir and dest == h7_out else dest
            checkpoint = source / f"{policy}.pt"
            log = source / f"{policy}_training.csv"
            if checkpoint.is_file():
                item = torch.load(checkpoint, map_location="cpu", weights_only=True)
                valid = item["config"] == expected and item["route_id"] == (None if policy == "raw" else route_id)
                if not valid:
                    raise ValueError(f"Existing ACT checkpoint has a different config or route: {checkpoint}")
                completed = []
                if log.is_file():
                    with log.open(encoding="utf-8-sig", newline="") as stream:
                        completed = [row for row in csv.DictReader(stream) if row.get("dev_first_step_mae")]
                if len(completed) >= config["epochs"] or (source != dest and not log.is_file()):
                    if source != dest and policy != "raw":
                        dest.mkdir(parents=True, exist_ok=True)
                        partial = dest / f"{policy}.part.pt"
                        copy2(checkpoint, partial)
                        partial.replace(dest / f"{policy}.pt")
                    print(f"Reusing ACT {checkpoint}", flush=True)
                    continue
            if args.act7_dir and dest == h7_out:
                raise ValueError(f"Existing ACT baseline is incomplete: {checkpoint}")
            run("train", hmm, dest, ["--policy", policy])
        for split in ("test", "test_fausto"):
            if any(ep["split"] == split for ep in catalog["episodes"]):
                run("evaluate", hmm, dest, ["--raw", str(raw), "--split", split])

    summary = []
    for split in ("test", "test_fausto"):
        if not any(ep["split"] == split for ep in catalog["episodes"]):
            continue
        a, b = [], []
        for folder, rows in ((h7_out, a), (h20_out, b)):
            with (folder / f"{split}_summary.csv").open(encoding="utf-8-sig", newline="") as handle:
                rows.extend(csv.DictReader(handle))
        if [(r["episode"], r["evaluated_frames"]) for r in a] != [(r["episode"], r["evaluated_frames"]) for r in b]:
            raise ValueError(f"ACT comparisons did not cover identical episodes/frame counts: {split}")
        for h7, h20 in zip(a, b):
            metrics = ("normalized_mae", "position_mm", "rotation_deg", "jaw_rad")
            if not all(np.isclose(float(h7[f"raw_{m}"]), float(h20[f"raw_{m}"]), rtol=1e-5) for m in metrics):
                raise ValueError(f"Shared raw ACT predictions differ: {split}/{h7['episode']}")
            summary.append(dict(split=split, episode=h7["episode"], evaluated_frames=h7["evaluated_frames"],
                                **{f"{label}_{m}": r[f"{source}_{m}"]
                                   for label, source, r in (("raw_act", "raw", h7),
                                                            ("hmm7_act", "routed", h7),
                                                            ("hmm20_act", "routed", h20))
                                   for m in metrics}))
    write_csv(args.out / "act_comparison.csv", summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, default=HERE / "prepared_expanded")
    p.add_argument("--hmm7", type=Path, default=HERE / "hmm7_expanded")
    p.add_argument("--data", type=Path, default=HERE.parents[1] / "data")
    p.add_argument("--out", type=Path, default=HERE / "hmm20_full_expanded")
    p.add_argument("--dev-csv", type=Path, default=HERE / "hmm20_thread_video_audit")
    p.add_argument("--weights", type=Path, default=HERE / "hmm20_thread_model_v3/best.pt")
    p.add_argument("--gripper", type=Path, default=HERE / "geometry_keypoint_run/best.pt")
    p.add_argument("--needle", type=Path, default=HERE / "geometry_needle_v2/best.pt")
    p.add_argument("--needle-cache", type=Path, default=HERE / "hmm20_original/candidates")
    p.add_argument("--needle-confidence", type=float, default=.30)
    p.add_argument("--jump-px", type=float, default=60.)
    p.add_argument("--stride", type=int, default=1, help="Original frames per visual update. Default: frame by frame.")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--iterations", type=int, default=18)
    p.add_argument("--with-act", action="store_true")
    p.add_argument("--act7-dir", type=Path, help="Optional matched and completed ACT run to reuse")
    p.add_argument("--act-epochs", type=int, default=6)
    p.add_argument("--act-batch", type=int, default=24)
    p.add_argument("--reference", type=Path, help="Optional independent fine-boundary reference CSV")
    args = p.parse_args()
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    if (min(args.batch, args.threads, args.stride, args.iterations, args.act_epochs, args.act_batch) < 1
            or not np.isfinite(args.jump_px) or args.jump_px <= 0 or not 0 <= args.needle_confidence <= 1):
        p.error("Invalid sampling, training or detector settings")
    if args.out == args.hmm7 or args.out == args.prepared:
        p.error("Use a separate output directory")
    catalog = load_json(args.prepared / "episodes.json")
    hmm7 = load_json(args.hmm7 / "hmm.json")
    if hmm7["variant"] != "hmm7" or hmm7["data_catalog"] != catalog:
        raise ValueError("The baseline HMM7 and prepared catalog must match")
    if args.with_act and not (HERE / "act.py").is_file():
        raise FileNotFoundError(HERE / "act.py")
    if args.with_act and args.act7_dir:
        prior = load_json(args.act7_dir / "run_settings.json")
        if prior["data"] != catalog:
            raise ValueError("Existing HMM7 ACT catalog differs from the prepared catalog")
        for policy in ("raw", "coarse", "fine"):
            if not (args.act7_dir / f"{policy}.pt").is_file():
                raise FileNotFoundError(args.act7_dir / f"{policy}.pt")
    args.out.mkdir(parents=True, exist_ok=True)
    fit_and_compare(args, catalog, hmm7)
    if args.reference:
        score_boundaries(args)
    if args.with_act:
        act_comparison(args, catalog)


if __name__ == "__main__":
    main()
