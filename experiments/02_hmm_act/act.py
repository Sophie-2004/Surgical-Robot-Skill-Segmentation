"""Train offline ACT policies on continuous within-episode action chunks."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from prepare import HERE, load_catalog

POS = [0, 1, 2, 10, 11, 12]
JAW = [9, 19]
ROTATION = [slice(3, 9), slice(13, 19)]
POLICIES = ("raw", "coarse", "fine")


def rotation_columns(q):
    x, y, z, w = (q / np.linalg.norm(q, axis=-1, keepdims=True)).T
    return np.column_stack((1 - 2*(y*y + z*z), 2*(x*y + z*w), 2*(x*z - y*w),
                            2*(x*y - z*w), 1 - 2*(x*x + z*z), 2*(y*z + x*w)))


def encode_pose(array):
    arms = [np.column_stack((a[:, :3], rotation_columns(a[:, 3:7]), a[:, 7]))
            for a in (array[:, :8], array[:, 8:])]
    return np.hstack(arms).astype(np.float32)


class Episode:
    def __init__(self, prepared, hmm, meta, row):
        key = row["key"]
        with np.load(prepared / f"{key}.npz") as data:
            self.state = encode_pose(data["state"])
            self.action = encode_pose(data["action"])
        with np.load(hmm / f"{key}.npz") as data:
            self.mode = data["mode"]
        self.stride = meta["stride"]
        h, w = meta["size"]
        frames = (len(self.state) + self.stride - 1) // self.stride
        self.rgb = [np.memmap(prepared / row["rgb"][view], dtype=np.uint8, mode="r",
                              shape=(frames, h, w, 3)) for view in meta["views"]]
        self.key = key
        self.split = row["split"]
        if len(self.mode) != len(self.action) or not np.isin(self.mode, (0, 1)).all():
            raise ValueError(f"Invalid HMM states for {key}")


class Chunks(Dataset):
    def __init__(self, episodes, split, mode, norm, length):
        self.episodes = episodes
        self.norm = norm
        self.steps = np.arange(length)
        anchors = []
        for i, ep in enumerate(episodes):
            if ep.split != split:
                continue
            frames = np.arange(0, len(ep.state), ep.stride)
            if mode is not None:
                frames = frames[ep.mode[frames] == mode]
            anchors.append(np.column_stack((np.full(len(frames), i), frames)))
        self.anchors = np.concatenate(anchors) if anchors else np.empty((0, 2), dtype=int)

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, index):
        i, t = self.anchors[index]
        ep = self.episodes[i]
        rgb = np.stack([view[t // ep.stride].transpose(2, 0, 1) for view in ep.rgb])
        steps = t + self.steps
        valid = steps < len(ep.action)
        # Routing labels select only the anchor. Future actions cross HMM boundaries.
        target = ep.action[np.minimum(steps, len(ep.action) - 1)]
        state = (ep.state[t] - self.norm["s_mean"]) / self.norm["s_scale"]
        target = (target - self.norm["a_mean"]) / self.norm["a_scale"]
        return rgb, state, target, valid, i, t, ep.mode[t]


class ACT(nn.Module):
    """Compact ACT with a visual backbone, CVAE encoder and action query decoder."""
    def __init__(self, steps, views, width=96, latent=16):
        super().__init__()
        self.vision = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(48, width, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((3, 5)),
        )
        self.state_token = nn.Linear(20, width)
        self.action_token = nn.Linear(20, width)
        self.latent_token = nn.Linear(latent, width)
        self.latent_head = nn.Linear(width, latent * 2)
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        self.posterior_pos = nn.Parameter(torch.randn(1, steps + 2, width) * .02)
        self.context_pos = nn.Parameter(torch.randn(1, views * 15 + 2, width) * .02)
        self.queries = nn.Parameter(torch.randn(1, steps, width) * .02)
        self.posterior = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, 4, width * 3, batch_first=True, norm_first=True),
            2, enable_nested_tensor=False)
        self.context = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, 4, width * 3, batch_first=True, norm_first=True),
            2, enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(width, 4, width * 3, batch_first=True, norm_first=True), 2)
        self.head = nn.Linear(width, 20)
        self.latent_size = latent

    def forward(self, rgb, state, target=None, valid=None):
        n, views, c, h, w = rgb.shape
        s = self.state_token(state)[:, None, :]
        kl = s.new_zeros(())
        if target is None:
            latent = s.new_zeros(n, self.latent_size)
        else:
            tokens = torch.cat((self.cls.expand(n, -1, -1), s, self.action_token(target)), dim=1)
            keep = torch.cat((torch.ones((n, 2), device=valid.device, dtype=torch.bool), valid), dim=1)
            mode = self.posterior(tokens + self.posterior_pos, src_key_padding_mask=~keep)[:, 0]
            mean, log_var = self.latent_head(mode).chunk(2, dim=-1)
            log_var = log_var.clamp(-12, 12)
            latent = mean + torch.randn_like(mean) * (0.5 * log_var).exp()
            kl = (-0.5 * (1 + log_var - mean.square() - log_var.exp()).sum(dim=-1)).mean()
        img = self.vision(rgb.reshape(n * views, c, h, w).float() / 255)
        img = img.flatten(2).transpose(1, 2).reshape(n, views * 15, -1)
        tokens = torch.cat((self.latent_token(latent)[:, None, :], s, img), dim=1)
        ctx = self.context(tokens + self.context_pos)
        return self.head(self.decoder(self.queries.expand(n, -1, -1), ctx)), kl


def normalization(episodes):
    train = [ep for ep in episodes if ep.split == "train"]
    result = {}
    for key, col in (("s", "state"), ("a", "action")):
        data = np.concatenate([getattr(ep, col) for ep in train])
        avg = np.zeros(20, dtype=np.float32)
        scale = np.ones(20, dtype=np.float32)
        indices = POS + JAW
        avg[indices] = data[:, indices].mean(axis=0)
        scale[indices] = np.maximum(data[:, indices].std(axis=0), 1e-4)
        result.update({f"{key}_mean": avg, f"{key}_scale": scale})
    return result


def nstart_loss(pred, target, valid):
    return ((pred - target).abs().mean(dim=-1) * valid).sum() / valid.sum()


@torch.inference_mode()
def development_loss(model, loader, device):
    model.eval()
    total = 0.0
    for rgb, state, target, *_ in loader:
        pred, _ = model(rgb.to(device), state.to(device))
        total += (pred[:, 0] - target[:, 0].to(device)).abs().mean(dim=-1).sum().item()
    return total / len(loader.dataset)


def train_policy(name, episodes, norm, config, route_id, args, device, out):
    mode = POLICIES.index(name) - 1 if name != "raw" else None
    train, dev = [Chunks(episodes, split, mode, norm, args.chunk) for split in ("train", "dev")]
    if not len(train) or not len(dev):
        raise ValueError(f"{name}: HMM has no train or dev anchors for this state")
    torch.manual_seed(args.seed)
    model = ACT(args.chunk, len(config["data"]["views"])).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(args.seed)
    tl = DataLoader(train, batch_size=args.batch, shuffle=True, generator=generator)
    dl = DataLoader(dev, batch_size=args.batch)
    best = float("inf")
    print(f"{name}: {len(train):,} train anchors / {len(dev):,} dev anchors", flush=True)
    with (out / f"{name}_training.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("epoch", "train_l1_plus_kl", "dev_first_step_mae"))
        for epoch in range(1, args.epochs + 1):
            model.train()
            sum_loss = 0.0
            for step, (rgb, state, target, valid, *_) in enumerate(tl, start=1):
                rgb, state, target, valid = [x.to(device) for x in (rgb, state, target, valid)]
                pred, kl = model(rgb, state, target, valid)
                loss = nstart_loss(pred, target, valid) + args.kl * kl
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
                sum_loss += loss.item() * len(rgb)
                if step % 250 == 0:
                    print(f"{name} epoch {epoch} batch {step}/{len(tl)}", flush=True)
            train_loss = sum_loss / len(train)
            dev_loss = development_loss(model, dl, device)
            print(f"{name} epoch {epoch}: train={train_loss:.4f} dev={dev_loss:.4f}", flush=True)
            writer.writerow((epoch, train_loss, dev_loss))
            file.flush()
            if not np.isfinite(dev_loss):
                raise ValueError(f"{name}: non-finite development loss")
            if dev_loss < best:
                best = dev_loss
                temp = out / f"{name}.tmp.pt"
                torch.save({"state_dict": model.state_dict(), "config": config, "epoch": epoch,
                            "route_id": route_id if name != "raw" else None}, temp)
                temp.replace(out / f"{name}.pt")


def rotation_mae(pred, target):
    # For an ill-conditioned 6D prediction, use a deterministic perpendicular axis.
    def axes(v):
        a = v[:, :3].copy()
        a[np.linalg.norm(a, axis=1) < 1e-7] = [1, 0, 0]
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        b = v[:, 3:] - (v[:, 3:] * a).sum(axis=1, keepdims=True) * a
        bad = np.linalg.norm(b, axis=1) < 1e-7
        if np.any(bad):
            e = np.eye(3)[np.argmin(np.abs(a[bad]), axis=1)]
            b[bad] = e - (e * a[bad]).sum(axis=1, keepdims=True) * a[bad]
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        return np.stack((a, b, np.cross(a, b)), axis=-1)

    errors = []
    for cols in ROTATION:
        trace = (axes(pred[:, cols]) * axes(target[:, cols])).sum(axis=(1, 2))
        errors.append(np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1))))
    return np.mean(errors, axis=0)


def errors(pred, target, norm):
    mae = np.abs(pred - target).mean(axis=1)
    pred = pred * norm["a_scale"] + norm["a_mean"]
    target = target * norm["a_scale"] + norm["a_mean"]
    diff = np.abs(pred - target)
    position = np.linalg.norm(diff[:, POS].reshape(-1, 2, 3), axis=-1).mean(axis=1) * 1000
    return np.column_stack((mae, position, rotation_mae(pred, target), diff[:, JAW].mean(axis=1)))


@torch.inference_mode()
def evaluate(episodes, norm, config, route_id, args, device, out):
    models = {}
    for name in POLICIES:
        checkpoint = args.raw if name == "raw" and args.raw else out / f"{name}.pt"
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["config"] != config or saved["route_id"] != (None if name == "raw" else route_id):
            raise ValueError(f"ACT run settings differ: {checkpoint}")
        model = ACT(args.chunk, len(config["data"]["views"])).to(device)
        model.load_state_dict(saved["state_dict"])
        models[name] = model.eval()

    test = Chunks(episodes, args.split, None, norm, args.chunk)
    if not len(test):
        raise ValueError(f"No evaluation anchors in split {args.split}")
    loader = DataLoader(test, batch_size=args.batch)
    columns = [f"{group}_{metric}" for group in ("raw", "routed")
               for metric in ("normalized_mae", "position_mm", "rotation_deg", "jaw_rad")]
    totals, counts = {}, {}
    with (out / f"{args.split}_frames.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("episode", "frame", "mode", *columns))
        for rgb, state, target, _, episode, frame, mode in loader:
            rgb, state = rgb.to(device), state.to(device)
            raw, _ = models["raw"](rgb, state)
            routed = torch.empty_like(raw[:, 0])
            for index, name in enumerate(("coarse", "fine")):
                selected = (mode == index).to(device)
                if selected.any():
                    pred, _ = models[name](rgb[selected], state[selected])
                    routed[selected] = pred[:, 0]
            gold = target[:, 0].numpy()
            metrics = np.hstack([errors(p.cpu().numpy(), gold, norm) for p in (raw[:, 0], routed)])
            for ep, t, m, result in zip(episode.tolist(), frame.tolist(), mode.tolist(), metrics):
                key = episodes[ep].key
                writer.writerow((key, t, ("coarse", "fine")[m], *result))
                totals.setdefault(key, np.zeros(len(columns)))
                totals[key] += result
                counts[key] = counts.get(key, 0) + 1

    overall = sum(totals.values()) / sum(counts.values())
    with (out / f"{args.split}_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("episode", "evaluated_frames", *columns))
        writer.writerow(("ALL", sum(counts.values()), *overall))
        writer.writerows((key, counts[key], *(totals[key] / counts[key])) for key in sorted(totals))
    print(f"{args.split} first-step normalized MAE: raw={overall[0]:.5f} routed={overall[4]:.5f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("train", "evaluate"))
    p.add_argument("--prepared", type=Path, default=HERE / "prepared")
    p.add_argument("--hmm", type=Path, default=HERE / "hmm7")
    p.add_argument("--out", type=Path, default=HERE / "act")
    p.add_argument("--raw", type=Path, help="Reuse the matched raw ACT when testing another HMM")
    p.add_argument("--policy", choices=POLICIES, help="Train only one policy to resume after an interruption")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--chunk", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split", default="test", choices=("test", "test_fausto", "pilot"), help="Evaluation split")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--kl", type=float, default=10)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = p.parse_args()
    if min(args.epochs, args.batch, args.chunk, args.threads) < 1 or args.lr <= 0 or args.kl < 0:
        p.error("Invalid training settings")
    torch.set_num_threads(args.threads)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable in this PyTorch environment")
    meta = load_catalog(args.prepared)
    hmm_bytes = (args.hmm / "hmm.json").read_bytes()
    route_id = hashlib.sha256(hmm_bytes).hexdigest()
    cfg = json.loads(hmm_bytes)
    if cfg["data_catalog"] != meta:
        p.error("HMM and ACT data catalogs differ")
    config = dict(data=meta, chunk=args.chunk, seed=args.seed, epochs=args.epochs,
                  batch=args.batch, lr=args.lr, kl=args.kl)
    episodes = [Episode(args.prepared, args.hmm, meta, row) for row in meta["episodes"]]
    norm = normalization(episodes)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.command == "train":
        if args.policy == "raw" and args.raw:
            p.error("--policy raw conflicts with --raw")
        for name in (args.policy,) if args.policy else POLICIES:
            if name != "raw" or not args.raw:
                train_policy(name, episodes, norm, config, route_id, args, device, args.out)
        (args.out / "run_settings.json").write_text(
            json.dumps(dict(**config, hmm=cfg["variant"], device=device, pytorch=str(torch.__version__),
                            normalization={k: v.tolist() for k, v in norm.items()}), indent=2),
            encoding="utf-8")
    else:
        evaluate(episodes, norm, config, route_id, args, device, args.out)


if __name__ == "__main__":
    main()
