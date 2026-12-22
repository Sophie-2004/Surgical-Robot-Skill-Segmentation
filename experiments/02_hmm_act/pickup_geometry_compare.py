"""Offline comparison of fixed SutureBot2 HMM7 versus HMM7 plus needle distance."""
import argparse
import csv
import hashlib
import json
import subprocess
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from time import perf_counter

import numpy as np


def jsonl(path):
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_rows(path, rows, columns):
    partial = path.with_suffix(".part")
    with partial.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    partial.replace(path)


def pickup_windows(catalog, data, splits):
    from prepare_geometry_labels import EXCLUDE, PICKUP, VIEW

    batches, clips, skipped = {}, {}, []
    for ep in catalog["episodes"]:
        if ep["split"] not in splits:
            continue
        key, batch = ep["key"], ep["batch"]
        root = data / batch / "dvrk_wound_closure"
        if batch not in batches:
            labels = defaultdict(list)
            for row in jsonl(root / "labels.jsonl"):
                if all(k in row for k in ("episode_index", "start_frame", "end_frame", "label")):
                    labels[row["episode_index"]].append(row)
            info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
            batches[batch] = info, labels
        info, labels = batches[batch]
        index = ep["episode_index"]
        for row in sorted(labels[index], key=lambda item: int(item["start_frame"])):
            label = row["label"]
            start = int(row["start_frame"])
            stop = min(int(row["end_frame"]), ep["frames"])
            if start < 0 or stop - start < 12 or not PICKUP.search(label) or EXCLUDE.search(label):
                continue
            video = root / info["video_path"].format(
                episode_chunk=index // info["chunks_size"], episode_index=index, video_key=VIEW)
            clips[key] = (ep, start, stop, label, video)
            break
        else:
            skipped.append(dict(episode=key, split=ep["split"], reason="no_matching_pickup_label"))
    return clips, skipped


class Detector:
    def __init__(self, args):
        import torch
        from train_needle_v2 import HEIGHT, NEEDLE, WIDTH, NeedleHead, old_model, prepare_backbone

        torch.set_num_threads(args.threads)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.size = WIDTH, HEIGHT
        self.gripper = old_model(args.gripper, self.device)
        ckpt = torch.load(args.needle, map_location="cpu", weights_only=True)
        if tuple(ckpt["input_size"]) != self.size or tuple(ckpt["points"]) != NEEDLE:
            raise ValueError("Unexpected V2 checkpoint metadata.")
        self.backbone = prepare_backbone(pretrained=False)
        self.backbone.load_state_dict(ckpt["backbone"])
        self.backbone.to(self.device)
        self.head = NeedleHead()
        self.head.load_state_dict(ckpt["head"])
        self.head.to(self.device).eval()
        print(f"Geometry inference device: {self.device}", flush=True)

    def predict(self, images, original_size):
        import torch
        from train_needle_v2 import POINTS, decode, features

        with torch.inference_mode():
            inputs = torch.as_tensor(np.stack(images), device=self.device)
            inputs = inputs.permute(0, 3, 1, 2).float() / 255.0
            sizes = torch.tensor(original_size, device=self.device).repeat(len(images), 1)
            grip, _ = decode(self.gripper(inputs), sizes)
            needle, score = decode(self.head(features(self.backbone, inputs)), sizes)
        grip = grip[:, [POINTS.index("left_tip"), POINTS.index("right_tip")]].numpy()
        pixel = np.linalg.norm(grip - needle[:, :1].numpy(), axis=-1)
        return pixel.min(axis=1) / np.hypot(*original_size), score[:, 0].numpy()


def infer_video(args, detector, ep, start, stop, video):
    from PIL import Image

    stream = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,avg_frame_rate,nb_frames", "-of", "json", str(video),
    ]))["streams"][0]
    width, height = stream["width"], stream["height"]
    if int(stream["nb_frames"]) != ep["frames"] or Fraction(stream["avg_frame_rate"]) != ep["fps"]:
        raise ValueError(f"Video/state frame count or fps mismatch: {video}")
    frames = np.arange(start, stop, args.stride)
    filt = rf"select=between(n\,{start}\,{stop-1})*not(mod(n-{start}\,{args.stride}))"
    command = ["ffmpeg", "-v", "error", "-nostdin", "-xerror", "-threads", "2",
               "-i", str(video), "-map", "0:v:0", "-an", "-vf", filt, "-frames:v",
               str(len(frames)), "-fps_mode", "passthrough", "-pix_fmt", "rgb24",
               "-threads", "1", "-f", "rawvideo", "pipe:1"]
    distance, score, images = [], [], []
    frame_bytes = width * height * 3
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        try:
            for i in range(len(frames)):
                raw = process.stdout.read(frame_bytes)
                if len(raw) != frame_bytes:
                    raise RuntimeError(f"Decoded {i}/{len(frames)} selected frames: {video}")
                image = Image.frombytes("RGB", (width, height), raw)
                images.append(np.asarray(image.resize(detector.size, Image.Resampling.BILINEAR)))
                if len(images) == args.batch or i + 1 == len(frames):
                    d, s = detector.predict(images, (width, height))
                    distance.extend(d)
                    score.extend(s)
                    images.clear()
            if process.wait() != 0:
                raise RuntimeError(f"FFmpeg failed: {video}")
        finally:
            if process.poll() is None:
                process.kill()
    return frames, np.asarray(distance), np.asarray(score)


def extract(args, clips):
    checkpoints = tuple(hashlib.sha256(path.read_bytes()).hexdigest() for path in
                        (args.gripper, args.needle))
    detector, outputs = None, {}
    for i, (key, (ep, start, stop, _, video)) in enumerate(clips.items(), 1):
        stat = video.stat()
        identity = (1, checkpoints, ep["fps"], ep["frames"], start, stop, args.stride,
                    stat.st_size, stat.st_mtime_ns)
        fingerprint = hashlib.sha256(repr(identity).encode()).hexdigest()[:20]
        cache = args.out / "distance_cache" / f"{key}_{fingerprint}.npz"
        if cache.is_file():
            with np.load(cache) as data:
                outputs[key] = tuple(data[name] for name in ("frame", "distance", "score"))
            print(f"[{i}/{len(clips)}] {key}: cached", flush=True)
            continue
        if detector is None:
            detector = Detector(args)
        print(f"[{i}/{len(clips)}] {key} {ep['split']} [{start}, {stop})", flush=True)
        before = perf_counter()
        frame, distance, score = infer_video(args, detector, ep, start, stop, video)
        if not (np.isfinite(distance).all() and np.isfinite(score).all()):
            raise ValueError(f"Non-finite detector output: {key}")
        partial = cache.with_suffix(".tmp.npz")
        np.savez_compressed(partial, frame=frame, distance=distance, score=score)
        partial.replace(cache)
        outputs[key] = frame, distance, score
        print(f"  {len(frame)} predictions in {perf_counter() - before:.1f}s", flush=True)
    return outputs


def load_routes(args, clips, run):
    routes = {}
    for key, (ep, _, _, _, _) in clips.items():
        with np.load(args.hmm / f"{key}.npz") as data:
            prob, mode = data["probability"], data["mode"]
        if (prob.shape != (ep["frames"],) or mode.shape != prob.shape or
                not np.isfinite(prob).all() or not np.isin(mode, (0, 1)).all()):
            raise ValueError(f"HMM7 route does not match prepared catalog: {key}")
        if (ep["split"] == "train") != (key in run["train_episodes"]):
            raise ValueError(f"HMM7 training split differs from prepared catalog: {key}")
        routes[key] = prob, mode
    return routes


def fit_distance(clips, predictions, routes, threshold, train_episodes):
    values, weights = [], []
    for key, (ep, _, _, _, _) in clips.items():
        if ep["split"] != "train":
            continue
        frame, distance, score = predictions[key]
        keep = score >= threshold
        if np.any(keep):
            values.extend(distance[keep])
            p = routes[key][0][frame[keep]]
            weights.extend(np.column_stack((1 - p, p)))
    x, w = np.asarray(values), np.asarray(weights)
    if len(x) < 20 or np.any(w.sum(axis=0) < 5):
        raise ValueError("Too few confident training observations for a two-state distance emission.")
    center = float(np.median(x))
    scale = float(max(np.percentile(x, 75) - np.percentile(x, 25), 1e-6))
    z = np.clip((x - center) / scale, -12, 12)
    count = w.sum(axis=0)
    mean = (w.T @ z) / count
    variance = np.maximum(np.sum(w * (z[:, None] - mean)**2, axis=0) / count, 0.12)
    return dict(center=center, scale=scale, mean=mean.tolist(), variance=variance.tolist(),
                effective_frames=count.tolist(), confident_frames=len(x), train_episodes=train_episodes)


def route_window(args, clip, prediction, baseline, run, geometry):
    from hmm import decode, emissions, forward, observations

    ep, start, stop, _, _ = clip
    model = {name: np.asarray(value) for name, value in run["parameters"].items()}
    with np.load(args.prepared / f"{ep['key']}.npz") as data:
        # Retain one extra frame for backward differences and the full trailing window.
        context = max(0, start - 13)
        obs, names = observations(data["state"][context:stop], ep["fps"], "hmm7")
    if names != run["features"]:
        raise ValueError("Local hmm.py features differ from the HMM7 checkpoint.")
    obs = np.clip((obs[start-context:] - model["center"]) / model["scale"], -12, 12)
    emission = emissions(obs, model["means"], model["var"])
    prob, mode = baseline
    prior = (np.array([1 - prob[start - 1], prob[start - 1]]) @ model["transition"]
             if start else model["initial"])
    replay = forward(emission, prior, model["transition"])[:, 1]
    if not np.allclose(replay, prob[start:stop], atol=1e-5, rtol=1e-5):
        raise ValueError(f"HMM7 replay differs from saved probabilities: {ep['key']}")
    frame, distance, score = prediction
    keep = score >= args.threshold
    z = np.clip((distance[keep] - geometry["center"]) / geometry["scale"], -12, 12)
    mean, variance = np.asarray(geometry["mean"]), np.asarray(geometry["variance"])
    log_factor = -0.5 * ((z[:, None] - mean)**2 / variance + np.log(variance))
    scaled = np.exp(log_factor - log_factor.max(axis=1, keepdims=True))
    emission[frame[keep] - start] *= scaled
    combined = forward(emission, prior, model["transition"])[:, 1]
    past_and_clip = np.r_[prob[:start], combined]
    settings = run["enter"], run["exit"], run["confirm"]
    combined_mode = decode(past_and_clip, *settings)[start:]
    if not np.array_equal(decode(prob[:stop], *settings)[start:], mode[start:stop]):
        raise ValueError(f"Saved HMM7 routing differs from local decode: {ep['key']}")
    return combined, combined_mode


def first_fine(modes, start):
    indexes = np.flatnonzero(modes == 1)
    return start + int(indexes[0]) if len(indexes) else None


def compare(args, clips, predictions, routes, run, geometry):
    summaries, rows = [], []
    for key, clip in clips.items():
        ep, start, stop, label, _ = clip
        if ep["split"] == "train":
            continue
        prediction = predictions[key]
        frame, distance, score = prediction
        base_prob, base_mode = (x[start:stop] for x in routes[key])
        prob, mode = route_window(args, clip, prediction, routes[key], run, geometry)
        sampled = dict(zip(frame.tolist(), zip(distance, score)))
        summaries.append(dict(episode=key, split=ep["split"], start=start, end_exclusive=stop,
                              label=label, frames=stop-start, sampled=len(frame),
                              confident=int(np.sum(score >= args.threshold)),
                              changed=int(np.sum(base_mode != mode)),
                              hmm7_first_fine=first_fine(base_mode, start),
                              geometry_first_fine=first_fine(mode, start),
                              hmm7_switches=int(np.count_nonzero(np.diff(base_mode))),
                              geometry_switches=int(np.count_nonzero(np.diff(mode)))))
        for i, number in enumerate(range(start, stop)):
            d, s = sampled.get(number, (None, None))
            kept = s is not None and s >= args.threshold
            rows.append(dict(episode=key, split=ep["split"], frame=number, needle_score=s,
                             distance_observed=d if kept else None,
                             hmm7_probability=base_prob[i], geometry_probability=prob[i],
                             hmm7_mode=int(base_mode[i]), geometry_mode=int(mode[i])))
    return summaries, rows


REF_COLUMNS = ("episode", "split", "start", "end_exclusive", "fine_lo", "fine_hi")


def score_reference(path, summaries, out):
    records = {row["episode"]: row for row in summaries}
    results, seen = [], set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if not row["fine_lo"].strip() and not row["fine_hi"].strip():
                continue
            key = row["episode"]
            ref = records[key]
            lo, hi = int(row["fine_lo"]), int(row["fine_hi"])
            if (key in seen or int(row["start"]) != ref["start"] or
                    int(row["end_exclusive"]) != ref["end_exclusive"] or
                    not ref["start"] <= lo <= hi < ref["end_exclusive"]):
                raise ValueError(f"Mismatched or invalid boundary reference: {key}")
            seen.add(key)
            for model in ("hmm7", "geometry"):
                first = ref[model + "_first_fine"]
                shift = None if first is None else (first - min(max(first, lo), hi))
                status = ("missing" if shift is None else "early" if shift < 0 else
                          "late" if shift > 0 else "hit")
                results.append(dict(episode=key, split=ref["split"], model=model, fine_lo=lo,
                                    fine_hi=hi, first_fine=first, status=status, signed_frames=shift))
    if not results:
        raise ValueError("No completed pickup boundary references.")
    write_rows(out / "boundary_scores.csv", results, list(results[0]))
    for split in sorted({r["split"] for r in results}):
        for model in ("hmm7", "geometry"):
            rows = [r for r in results if r["split"] == split and r["model"] == model]
            errors = [abs(r["signed_frames"]) for r in rows if r["signed_frames"] is not None]
            hits = sum(r["status"] == "hit" for r in rows)
            median = float(np.median(errors)) if errors else None
            print(f"{split} {model}: {hits}/{len(rows)} hits, {len(rows)-len(errors)} missing, "
                  f"median absolute distance to interval (detected only) = {median} frames")


def make_review(args, clips):
    folder = args.out / "review"
    folder.mkdir(parents=True, exist_ok=True)
    entries = []
    for key, (ep, start, stop, label, video) in clips.items():
        if ep["split"] != "test":
            continue
        target = folder / key
        target.mkdir(exist_ok=True)
        expected = {f"{i:06}.jpg" for i in range(start, stop)}
        if {p.name for p in target.glob("*.jpg")} != expected:
            filt = rf"select=between(n\,{start}\,{stop-1}),scale=768:-2"
            subprocess.run([
                "ffmpeg", "-v", "error", "-nostdin", "-xerror", "-y", "-threads", "2",
                "-i", str(video), "-map", "0:v:0", "-an", "-vf", filt,
                "-frames:v", str(stop-start), "-fps_mode", "passthrough", "-q:v", "5",
                "-threads", "1", "-start_number", str(start), str(target / "%06d.jpg"),
            ], check=True)
            if not expected.issubset(p.name for p in target.glob("*.jpg")):
                raise RuntimeError(f"Incomplete review frames: {key}")
        entries.append(dict(episode=key, split=ep["split"], start=start, end_exclusive=stop, label=label))
        print(f"Review frames: {key}", flush=True)
    payload = json.dumps(entries, ensure_ascii=False).replace("<", r"\u003c")
    html = """<!doctype html><meta charset="utf-8"><title>取针阶段边界复核</title>
<style>body{font:17px system-ui;margin:1.4em;background:#17202a;color:#eee}
button,input,select{font:inherit;margin:0.25em} img{display:block;max-width:100%;margin-top:1em}
#range{width:min(760px,95vw)}</style>
<h1>取针阶段边界复核</h1>
<p>找第一次从接近转入针尖附近的精细对准或夹取。把最早和最晚都说得通的切换帧记录为区间。
能定位到一帧时上下界相同。无法判断的片段留空。</p>
<select id="episode"></select><span id="label"></span><br>
<button id="prev">上一帧</button><button id="next">下一帧</button>
<label>原始帧 <input id="number" type="number"></label><br>
<input id="range" type="range"><br>
<button id="lo">记录下界</button><button id="hi">记录上界</button>
<button id="clear">清除本段</button><button id="save">导出标注 CSV</button>
<span id="status"></span><img id="image" alt="当前原始帧">
<script>
const rows = __ROWS__;
const byId = id => document.getElementById(id);
const episode = byId('episode'), slider = byId('range'), number = byId('number');
const storeKey = 'pickup-boundaries:' + location.pathname;
let marks = {};
try { marks = JSON.parse(localStorage.getItem(storeKey) || '{}'); } catch {}
for (const r of rows) episode.add(new Option(r.episode, r.episode));
const row = () => rows[episode.selectedIndex];
function setFrame(frame) {
  const r = row();
  frame = Math.min(r.end_exclusive-1, Math.max(r.start, Math.trunc(frame)));
  number.value = slider.value = frame;
  byId('image').src = r.episode + '/' + String(frame).padStart(6, '0') + '.jpg';
  const pair = marks[r.episode] || {};
  byId('status').textContent = '下界 ' + (pair.fine_lo ?? '空') + ' / 上界 ' + (pair.fine_hi ?? '空');
}
function selectEpisode() {
  const r = row();
  number.min = slider.min = r.start;
  number.max = slider.max = r.end_exclusive-1;
  byId('label').textContent = r.label;
  setFrame(r.start);
}
function keep() {
  try { localStorage.setItem(storeKey, JSON.stringify(marks)); } catch {}
  setFrame(+number.value);
}
episode.onchange = selectEpisode;
slider.oninput = () => setFrame(+slider.value);
number.onchange = () => setFrame(+number.value);
byId('prev').onclick = () => setFrame(+number.value-1);
byId('next').onclick = () => setFrame(+number.value+1);
for (const [id, field] of [['lo','fine_lo'], ['hi','fine_hi']]) {
  byId(id).onclick = () => {
    (marks[row().episode] ??= {})[field] = +number.value;
    keep();
  };
}
byId('clear').onclick = () => { delete marks[row().episode]; keep(); };
byId('save').onclick = () => {
  const lines = ['episode,split,start,end_exclusive,fine_lo,fine_hi'];
  for (const r of rows) {
    const {fine_lo: lo, fine_hi: hi} = marks[r.episode] || {};
    if ((lo == null) !== (hi == null) || (lo != null && lo > hi)) {
      alert(r.episode + ' 的边界不完整或顺序错误。');
      return;
    }
    lines.push([r.episode, r.split, r.start, r.end_exclusive, lo ?? '', hi ?? ''].join(','));
  }
  const url = URL.createObjectURL(new Blob([lines.join('\\n') + '\\n'], {type:'text/csv'}));
  const a = document.createElement('a');
  a.href = url;
  a.download = 'boundary_reference.csv';
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
selectEpisode();
</script>"""
    (folder / "index.html").write_text(html.replace("__ROWS__", payload), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("prepared_expanded"))
    parser.add_argument("--hmm", type=Path, default=Path("hmm7_expanded"))
    parser.add_argument("--data", type=Path, default=Path("../../data"))
    parser.add_argument("--gripper", type=Path, default=Path("geometry_keypoint_run/best.pt"))
    parser.add_argument("--needle", type=Path, default=Path("geometry_needle_v2/best.pt"))
    parser.add_argument("--out", type=Path, default=Path("pickup_geometry_compare"))
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.30)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--review", action="store_true", help="Export exact Jesse test frames and a boundary labeling page")
    parser.add_argument("--reference", type=Path, help="Score saved predictions against hand-marked intervals")
    args = parser.parse_args()
    if args.reference:
        with (args.out / "episode_summary.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            for name in ("start", "end_exclusive", "hmm7_first_fine", "geometry_first_fine"):
                row[name] = int(row[name]) if row[name] else None
        score_reference(args.reference, rows, args.out)
        return
    if min(args.stride, args.batch, args.threads) < 1 or not 0 <= args.threshold <= 1:
        parser.error("Stride, batch and threads must be positive and threshold must be in [0, 1].")
    catalog = json.loads((args.prepared / "episodes.json").read_text(encoding="utf-8"))
    run = json.loads((args.hmm / "hmm.json").read_text(encoding="utf-8"))
    if run["variant"] != "hmm7" or run["data_catalog"] != catalog:
        raise ValueError("Expected the HMM7 run trained on this exact prepared catalog.")
    splits = ("train", "dev", "test")
    clips, skipped = pickup_windows(catalog, args.data, splits)
    split_counts = {split: sum(clip[0]["split"] == split for clip in clips.values()) for split in splits}
    print(f"Pickup windows: {split_counts}; skipped without matching label: {len(skipped)}")
    if not split_counts["train"] or not split_counts["test"]:
        raise ValueError("Expected pickup windows in both training and Jesse test splits.")
    routes = load_routes(args, clips, run)
    (args.out / "distance_cache").mkdir(parents=True, exist_ok=True)
    write_rows(args.out / "skipped.csv", skipped, ("episode", "split", "reason"))
    predictions = extract(args, clips)
    geometry = fit_distance(clips, predictions, routes, args.threshold,
                            [key for key, clip in clips.items() if clip[0]["split"] == "train"])
    summaries, rows = compare(args, clips, predictions, routes, run, geometry)
    write_rows(args.out / "episode_summary.csv", summaries, list(summaries[0]))
    write_rows(args.out / "frames.csv", rows, list(rows[0]))
    template = args.out / "boundary_reference_template.csv"
    if not template.exists():
        write_rows(template, [{name: row.get(name) for name in REF_COLUMNS} for row in summaries
                              if row["split"] == "test"], REF_COLUMNS)
    (args.out / "settings.json").write_text(
        json.dumps(dict(stride=args.stride, threshold=args.threshold, distance=geometry,
                        baseline=str(args.hmm.resolve()), selection=split_counts), indent=2),
        encoding="utf-8")
    print(f"Saved {len(summaries)} dev/test comparisons to {args.out}", flush=True)
    if args.review:
        make_review(args, clips)


if __name__ == "__main__":
    main()
