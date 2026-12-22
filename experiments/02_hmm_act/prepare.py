"""Check episode alignment and cache data needed for HMM and ACT."""
import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
BATCHES = ("lerobot_jesse_batch_1", "lerobot_jesse_batch_2")
DEV = {3, 7, 11, 15}
STATE, ACTION = "observation.state", "action"
CAMERAS = ("endoscope.left", "wrist.left", "wrist.right")
WIDTH, HEIGHT = 128, 72


def jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def check_names(info):
    for column, pose, jaw in ((STATE, "pose", "jaw"), (ACTION, "sp", "jaw_sp")):
        names = [name for arm in ("psm1", "psm2") for name in (
            *(f"{arm}_{pose}.position.{axis}" for axis in "xyz"),
            *(f"{arm}_{pose}.orientation.{axis}" for axis in "xyzw"),
            f"{arm}_{jaw}",
        )]
        if info["features"][column]["names"][0] != names:
            raise ValueError(f"Unexpected column order: {column}")


def read_episode(path, index, fps):
    table = pq.read_table(path, columns=[STATE, ACTION, "frame_index", "episode_index", "timestamp"])
    length = table.num_rows
    frames = np.arange(length)
    timestamps = table["timestamp"].to_numpy()
    if (not np.array_equal(table["frame_index"].to_numpy(), frames)
            or not np.all(table["episode_index"].to_numpy() == index)
            or not np.allclose(timestamps, frames / fps, atol=0.001, rtol=0)):
        raise ValueError(f"Episode/frame/time mismatch: {path}")
    arrays = [np.asarray(table[key].to_pylist(), dtype=np.float32) for key in (STATE, ACTION)]
    for x in arrays:
        if x.shape != (length, 16) or not np.isfinite(x).all():
            raise ValueError(f"Invalid state/action values: {path}")
        if np.any(np.linalg.norm(x[:, 3:7], axis=1) < 1e-6) or np.any(
                np.linalg.norm(x[:, 11:15], axis=1) < 1e-6):
            raise ValueError(f"Zero quaternion: {path}")
    return arrays


def cache_video(video, dst, length, fps, stride):
    from fractions import Fraction
    result = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=nb_frames,avg_frame_rate", "-of", "json", str(video),
    ])
    stream = json.loads(result)["streams"][0]
    if int(stream["nb_frames"]) != length or Fraction(stream["avg_frame_rate"]) != fps:
        raise ValueError(f"Video length/fps mismatch: {video}")
    frames = (length + stride - 1) // stride
    expected_bytes = frames * HEIGHT * WIDTH * 3
    if dst.is_file() and dst.stat().st_size == expected_bytes:
        return
    partial = dst.with_suffix(".part")
    filters = rf"select=not(mod(n\,{stride})),scale={WIDTH}:{HEIGHT}:flags=area"
    subprocess.run([
        "ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-xerror", "-y",
        "-threads", "4", "-i", str(video), "-map", "0:v:0", "-an",
        "-vf", filters, "-fps_mode", "passthrough", "-pix_fmt", "rgb24",
        "-threads", "1", "-f", "rawvideo", str(partial),
    ], check=True)
    if partial.stat().st_size != expected_bytes:
        raise ValueError(f"Decoded frame count mismatch: {video}")
    partial.replace(dst)


def load_catalog(prepared):
    return json.loads((prepared / "episodes.json").read_text(encoding="utf-8"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=PROJECT / "data")
    p.add_argument("--out", type=Path)
    p.add_argument("--expanded", action="store_true", help="Prepare the full 109-episode selection")
    p.add_argument("--views", choices=("one", "three"), default="three")
    p.add_argument("--stride", type=int, default=3)
    args = p.parse_args()
    if args.stride < 1:
        p.error("stride must be positive")
    views = CAMERAS[:1] if args.views == "one" else CAMERAS
    args.out = args.out or HERE / ("prepared_expanded" if args.expanded else "prepared")
    args.out.mkdir(parents=True, exist_ok=True)
    rows, pickup_rows = [], []
    manifest = "source_manifest_expanded.json" if args.expanded else "source_manifest.json"
    source = json.loads((PROJECT / manifest).read_text(encoding="utf-8"))
    revision = source["revision"]
    additions = {entry["name"]: entry for entry in source.get("additional_batches", [])}
    for batch_index, batch in enumerate((*BATCHES, *additions), start=1):
        root = args.data / batch / "dvrk_wound_closure"
        info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
        check_names(info)
        fps = int(info["fps"])
        catalog = {r["episode_index"]: r["length"] for r in jsonl(root / "meta/episodes.jsonl")}
        indexes = sorted(int(Path(f["path"]).stem.rsplit("_", 1)[-1]) for f in source["files"]
                         if f["path"].startswith(batch + "/") and f["path"].endswith(".parquet"))
        expected = additions[batch]["episode_ids"] if batch in additions else list(range(info["total_episodes"]))
        if indexes != expected:
            raise ValueError(f"Unexpected released episode IDs: {batch}")
        extra = sorted(i for i in catalog if i >= info["total_episodes"])
        if extra:
            print(f"{batch}: metadata-only episode IDs skipped: {extra}", flush=True)
        annotations = jsonl(root / "labels.jsonl")
        for index in indexes:
            if batch in additions:
                split = additions[batch]["split"]
            elif batch_index == 2:
                split = "pilot" if index == 2 else "test"
            else:
                split = "dev" if index in DEV else "train"
            key = f"b{batch_index}_{index:06d}"
            kwargs = dict(episode_chunk=index // info["chunks_size"], episode_index=index)
            state, action = read_episode(root / info["data_path"].format(**kwargs), index, fps)
            length = len(state)
            catalog_length = catalog.get(index)
            if length != catalog_length:
                print(f"{key}: meta length {catalog_length}, released data length {length}", flush=True)
            cache_rows = {}
            for view in views:
                video_key = f"observation.images.{view}"
                video = root / info["video_path"].format(video_key=video_key, **kwargs)
                dst = args.out / f"{key}_{view}_s{args.stride}.rgb"
                cache_video(video, dst, length, fps, args.stride)
                cache_rows[view] = dst.name
            temp = args.out / f"{key}.tmp.npz"
            np.savez(temp, state=state, action=action)
            temp.replace(args.out / f"{key}.npz")
            rows.append(dict(key=key, batch=batch, episode_index=index, frames=length,
                             split=split, fps=fps, rgb=cache_rows, catalog_frames=catalog_length))
            # Review the first pickup only. Dataset descriptions never enter model inputs.
            labels = sorted((r for r in annotations if r.get("episode_index") == index
                             and r.get("label") and "start_frame" in r and "end_frame" in r),
                            key=lambda r: r["start_frame"])
            pickup_rows.append((key, split, labels[0]["start_frame"] if labels else "",
                                labels[0]["end_frame"] if labels else "",
                                labels[0]["label"] if labels else ""))
            print(f"{key} {split}: {length:,} synchronized frames", flush=True)
    with (args.out / "first_action_review.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(("episode", "split", "start", "end_exclusive", "first_official_action",
                         "fine_lo", "fine_hi"))
        writer.writerows((*row, "", "") for row in pickup_rows)
    temp = args.out / "episodes.tmp"
    temp.write_text(json.dumps(dict(revision=revision, stride=args.stride, views=views,
                                    size=[HEIGHT, WIDTH], episodes=rows), indent=2), encoding="utf-8")
    temp.replace(args.out / "episodes.json")


if __name__ == "__main__":
    main()
