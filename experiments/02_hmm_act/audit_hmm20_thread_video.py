"""Audit frame-by-frame V3 suture candidates on whole SutureBot2 dev episodes."""
import argparse
import json
from pathlib import Path
from shutil import which
from time import perf_counter

import numpy as np

from train_hmm20_thread_targets import CHANNELS, HERE, head_model, save_rows
from train_hmm20_thread_targets_v3 import CLASSES, make_head

ARMS = ("left", "right")
VALUE_FIELDS = ("target_x", "target_y", "target_axis_deg", "axis_vector_norm",
                "tip_x", "tip_y", "tip_peak", "base_x", "base_y", "base_peak",
                "distance_norm", "axis_difference_deg")


def unsigned_difference(a, b):
    return np.abs((a - b + 90) % 180 - 90)


class VideoDetector:
    def __init__(self, args):
        import torch
        from train_needle_v2 import HEIGHT, POINTS, WIDTH, old_model, prepare_backbone

        self.size = WIDTH, HEIGHT
        self.device = torch.device("cpu")
        checkpoint = torch.load(args.weights, map_location=self.device, weights_only=True)
        if (checkpoint["geometry"] != "thread_targets_v3" or not checkpoint["flip_left"]
                or tuple(checkpoint["input_size"]) != self.size
                or tuple(checkpoint["classes"]) != CLASSES or tuple(checkpoint["channels"]) != CHANNELS
                or checkpoint["angle_encoding"] != "cos2_sin2"):
            raise ValueError("Unexpected V3 checkpoint metadata.")
        self.backbone = prepare_backbone(pretrained=False)
        self.backbone.load_state_dict(checkpoint["backbone"])
        self.detector = head_model().eval()
        self.detector.load_state_dict(checkpoint["detector"])
        self.reranker = make_head().eval()
        self.reranker.load_state_dict(checkpoint["head"])
        self.gripper = old_model(args.gripper, self.device)
        self.tip_indices = [POINTS.index(f"{arm}_tip") for arm in ARMS]
        self.base_indices = [POINTS.index(f"{arm}_base") for arm in ARMS]
        self.model_seconds = 0.0

    def predict(self, images, original_size):
        import torch
        from train_needle_v2 import decode, features

        self.original_size = original_size
        n = len(images)
        start = perf_counter()
        with torch.inference_mode():
            pixels = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255
            sizes = torch.tensor(original_size).repeat(n, 1)
            grip, grip_peaks = decode(self.gripper(pixels), sizes)
            # Match training: left uses the mirrored image, right uses the original.
            levels = [level.half().float() for level in
                      features(self.backbone, torch.cat((pixels.flip(-1), pixels)))]
            position_logits = self.detector(levels)[:, ::2].contiguous()
            positions, axes, logits = self.reranker(levels[0], levels[-1].mean(dim=(-2, -1)), position_logits)
            probs = logits.softmax(dim=1)
            category = probs.argmax(dim=1)
            channel = category.clamp(max=len(CLASSES) - 2)
            batch_index = torch.arange(2 * n)
            all_xy, _ = decode(positions, sizes.repeat(2, 1))
            xy = all_xy[batch_index, channel]
            peak = positions.flatten(2).argmax(dim=2)[batch_index, channel]
            axis = axes.flatten(2)[batch_index, :, peak]
            xy[:n, 0] = original_size[0] - 1 - xy[:n, 0]
            axis[:n, 1] *= -1
            axis_norm = axis.norm(dim=1)
            angle = (0.5 * torch.rad2deg(torch.atan2(axis[:, 1], axis[:, 0]))) % 180
            angle[axis_norm <= 1e-6] = torch.nan
            missing = category == len(CLASSES) - 1
            xy[missing] = torch.nan
            angle[missing] = torch.nan
            axis_norm[missing] = torch.nan

            xy = xy.reshape(2, n, 2).transpose(0, 1)
            tips, bases = grip[:, self.tip_indices], grip[:, self.base_indices]
            span = tips - bases
            tool_angle = torch.rad2deg(torch.atan2(span[..., 1], span[..., 0]))
            angle = angle.reshape(2, n).T
            difference = ((angle - tool_angle + 90) % 180 - 90).abs()
            difference[span.norm(dim=-1) <= 1e-6] = torch.nan
            distance = (xy - tips).norm(dim=-1) / np.hypot(*original_size)
            values = torch.cat((
                xy, angle[..., None], axis_norm.reshape(2, n).T[..., None],
                tips, grip_peaks[:, self.tip_indices, None], bases, grip_peaks[:, self.base_indices, None],
                distance[..., None], difference[..., None],
            ), dim=-1)
            results, scores = values.numpy(), probs.reshape(2, n, len(CLASSES)).transpose(0, 1).numpy()
        self.model_seconds += perf_counter() - start
        return results, scores


def arm_summary(episode, arm, frames, values, scores, fps, model_seconds, wall_seconds):
    kind = scores.argmax(axis=1)
    offered = kind != CLASSES.index("none")
    available = int(np.isfinite(values[:, -2]).sum())
    angle_available = int(np.isfinite(values[:, -1]).sum())
    adjacent = np.diff(frames) == 1
    both = adjacent & offered[:-1] & offered[1:]
    same_kind = both & (kind[1:] == kind[:-1])
    delta_px = np.linalg.norm(np.diff(values[:, :2], axis=0)[same_kind], axis=1)
    angle_pairs = same_kind & np.isfinite(values[:-1, 2]) & np.isfinite(values[1:, 2])
    delta_angle = unsigned_difference(values[1:, 2][angle_pairs], values[:-1, 2][angle_pairs])
    count = len(frames)
    return dict(
        episode=episode, arm=arm, frames=count, source_fps=fps, model_seconds=round(model_seconds, 3),
        wall_seconds=round(wall_seconds, 3), wall_fps=round(count / wall_seconds, 3),
        model_ms_per_frame=round(1000 * model_seconds / count, 3),
        distance_candidates=available, angle_candidates=angle_available,
        distance_coverage_pct=round(100 * available / count, 2),
        angle_coverage_pct=round(100 * angle_available / count, 2),
        adjacent_both_offered=int(both.sum()),
        class_switches=int((both & (kind[1:] != kind[:-1])).sum()),
        appearance_toggles=int((adjacent & (offered[1:] != offered[:-1])).sum()),
        same_class_position_pairs=len(delta_px), same_class_axis_pairs=len(delta_angle),
        position_jump_p95_px=round(float(np.percentile(delta_px, 95)), 3) if len(delta_px) else None,
        axis_jump_p95_deg=round(float(np.percentile(delta_angle, 95)), 3) if len(delta_angle) else None,
        **{f"{name}_frames": int((kind == i).sum()) for i, name in enumerate(CLASSES)},
    )


def frame_rows(episode, frames, values, scores, size):
    for frame, frame_values, frame_scores in zip(frames, values, scores):
        for arm, v, p in zip(ARMS, frame_values, frame_scores):
            yield dict(
                episode=episode, frame=int(frame), arm=arm, view_width=size[0], view_height=size[1],
                target_kind=CLASSES[int(np.argmax(p))],
                **{name: float(value) if np.isfinite(value) else None for name, value in zip(VALUE_FIELDS, v)},
                **{f"p_{name}": float(value) for name, value in zip(CLASSES, p)},
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, default=HERE / "prepared_expanded")
    p.add_argument("--data", type=Path, default=HERE.parents[1] / "data")
    p.add_argument("--weights", type=Path, default=HERE / "hmm20_thread_model_v3/best.pt")
    p.add_argument("--gripper", type=Path, default=HERE / "geometry_keypoint_run/best.pt")
    p.add_argument("--out", type=Path, default=HERE / "hmm20_thread_video_audit")
    p.add_argument("--batch", type=int, default=4, help="Consecutive video frames per CPU batch.")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    args.stride = 1
    if min(args.batch, args.threads) < 1:
        p.error("Batch and threads must be positive.")
    for executable in ("ffmpeg", "ffprobe"):
        if which(executable) is None:
            p.error(f"{executable} is not on PATH.")

    import torch
    from full_geometry_compare import full_episodes
    from pickup_geometry_compare import infer_video

    torch.set_num_threads(args.threads)
    catalog = json.loads((args.prepared / "episodes.json").read_text(encoding="utf-8-sig"))
    clips = full_episodes(catalog, args.data, {"dev"})
    if not clips:
        raise ValueError("No dev episodes in the prepared catalog.")
    detector = VideoDetector(args)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"CPU audit: {len(clips)} full dev episodes, {sum(c[2] for c in clips.values()):,} frames.", flush=True)
    report = []
    for i, (key, (episode, start, stop, _, video)) in enumerate(sorted(clips.items()), 1):
        print(f"[{i}/{len(clips)}] {key}: {stop:,} frames", flush=True)
        detector.model_seconds = 0.0
        before = perf_counter()
        frames, values, scores = infer_video(args, detector, episode, start, stop, video)
        wall_seconds = perf_counter() - before
        if values.shape != (len(frames), len(ARMS), len(VALUE_FIELDS)) or not np.isfinite(scores).all():
            raise ValueError(f"Unexpected frame predictions: {key}")
        partial = args.out / f"{key}.csv.part"
        save_rows(partial, list(frame_rows(key, frames, values, scores, detector.original_size)))
        partial.replace(args.out / f"{key}.csv")
        for ai, arm in enumerate(ARMS):
            report.append(arm_summary(key, arm, frames, values[:, ai], scores[:, ai],
                                      episode["fps"], detector.model_seconds, wall_seconds))
        print(f"  Done: {wall_seconds:.1f} s, {len(frames) / wall_seconds:.1f} frames/s", flush=True)
    save_rows(args.out / "episode_summary.csv", report)
    print(f"Summary: {args.out.resolve() / 'episode_summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
