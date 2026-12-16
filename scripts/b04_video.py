"""Synthetic film post-production. Outputs pixel crops only, no vehicle interface."""

from itertools import product
import numpy as np
from scripts.batch03_video import project
from scripts.offline_crop import smooth
from scripts.run_batch02 import table


def footage(case, seed, n, frames):
    rng = np.random.default_rng(seed)
    t = np.arange(frames)[:, None] / 25
    a = t * rng.uniform(0.55, 1.12, (1, n)) + rng.uniform(0, 6.28, (1, n))
    line = np.broadcast_to(np.linspace(-1, 1, frames)[:, None], a.shape)
    zero = np.zeros_like(a)
    z = 5 + zero
    if case == 10:
        x, y = 2.1 * line, zero
    elif case == 11:
        x, y = zero, 1.3 * line
    elif case == 12:
        x, y = 2 * np.sin(a + 0.5 * np.sin(2 * a)), zero
    elif case == 13:
        x, y = 1.25 * np.cos(a), 1.25 * np.sin(a)
    elif case == 14:
        x, y = 2.1 * line, 0.95 * np.sin(a)
    elif case == 15:
        x, y = 2 * np.sin(a), np.sin(2 * a)
    elif case == 16:
        x, y, z = 1.8 * np.cos(a), np.sin(a), 5 + line
    elif case == 17:
        phase = rng.uniform(0, 6.28, (2, 1, n))
        x, y = [
            scale * np.sin(a + q) + 0.4 * np.cos(2.3 * a + q)
            for scale, q in zip([1.7, 0.7], phase)
        ]
    elif case in (18, 19):
        mix = 0.5 + 0.5 * np.tanh(3 * np.sin(0.8 * t))
        x = 2.4 * ((1 - mix) * np.sin(a) + mix * np.cos(1.7 * a))
        y = 1.2 * ((1 - mix) * np.sin(2 * a) + mix * np.sin(0.8 * a))
        z = 4.7 + 0.9 * np.cos(a)
    else:
        raise ValueError(case)
    center = np.stack([x, y, z], -1)
    corners = np.array(list(product([-1, 1], repeat=3))) * [0.43, 0.32, 0.23]
    return project(center[..., None, :] + corners, 70.0)


def trailing(x, k):
    c = np.cumsum(np.concatenate([np.zeros_like(x[:1]), x]), axis=0)
    i = np.arange(1, len(c))
    return (c[i] - c[np.maximum(i - k, 0)]) / np.minimum(i, k)[:, None, None]


def fit_editors(smoke):
    # GRU distills an offline reference. PPO selects one of three crop filters.
    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(67000)
    gru = nn.GRU(2, 24)
    head = nn.Linear(24, 2)
    net = nn.Sequential(nn.Linear(6, 32), nn.Tanh(), nn.Linear(32, 4))
    opt = torch.optim.Adam([*gru.parameters(), *head.parameters()], lr=0.003)
    agent = torch.optim.Adam(net.parameters(), lr=0.003)
    logs = []
    for i in range(2 if smoke else 60):
        b = footage(10 + i % 9, 67000 + i, 8 if smoke else 32, 32 if smoke else 128)
        x = torch.tensor(b[..., :2], dtype=torch.float32)
        target = torch.tensor(smooth(b[..., :2], 16), dtype=torch.float32)
        loss = (((x + 0.04 * head(gru(x - 0.5)[0]) - target) / 0.04) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            features, paths = filters(x)
            logits = net(features)
            dist = torch.distributions.Categorical(logits=logits[..., :3])
            index = dist.sample()
            old = dist.log_prob(index)
            crop = paths.gather(2, index[..., None, None].expand(-1, -1, 1, 2)).squeeze(
                2
            )
            reward = -10 * (crop - x).square().sum(-1)
            reward[2:] -= 40 * torch.diff(crop, n=2, dim=0).square().sum(-1)
            ret = torch.zeros_like(reward)
            future = 0
            for j in reversed(range(len(ret))):
                future = reward[j] + 0.9 * future
                ret[j] = future
            adv = ret - logits[..., 3]
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        for _ in range(4):
            out = net(features)
            d = torch.distributions.Categorical(logits=out[..., :3])
            ratio = (d.log_prob(index) - old).exp()
            objective = (
                -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
                + 0.5 * (out[..., 3] - ret).square().mean()
            )
            agent.zero_grad()
            objective.backward()
            agent.step()
        logs.append(
            dict(step=i + 1, gru_loss=loss.item(), edit_reward=reward.mean().item())
        )
    return (gru.eval(), head.eval(), net.eval()), logs


def filters(x):
    import torch

    def rolling(k):
        c = torch.cat([torch.zeros_like(x[:1]), x]).cumsum(0)
        i = torch.arange(1, len(c))
        return (c[i] - c[(i - k).clamp_min(0)]) / i.clamp_max(k)[:, None, None]

    paths = torch.stack((x, rolling(3), rolling(7)), 2).clamp(0.23, 0.77)
    return (paths - 0.5).flatten(2), paths


def edit(box, models):
    import torch

    c = box[..., :2]
    gru, head, agent = models
    with torch.no_grad():
        x = torch.tensor(c, dtype=torch.float32)
        g = x + 0.04 * head(gru(x - 0.5)[0])
        feat, paths = filters(x)
        idx = agent(feat)[..., :3].argmax(-1)
        chosen = paths.gather(2, idx[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
    return {
        k: v.clip(0.23, 0.77)
        for k, v in dict(
            direct=c,
            history=trailing(c, 5),
            gru=g.numpy(),
            ppo=chosen.numpy(),
            offline=smooth(c, 16),
        ).items()
    }


def metrics(box, crop):
    c = box[..., :2]
    h = box[..., 2:] / 2
    source = (abs(c - 0.5) + h <= 0.5 + 1e-9).all(-1)
    vis = (abs(c - crop) + h <= 0.23 + 1e-9).all(-1)
    run = np.zeros(vis.shape[1], int)
    longest = run.copy()
    for v in vis:
        run = (run + 1) * v
        longest = np.maximum(longest, run)
    return dict(
        source=source.mean(),
        visible=vis.mean(),
        conditional=vis[source].mean() if source.any() else None,
        complete=vis.all(0).mean(),
        longest_s=longest.mean() / 25,
        center_rms=np.sqrt(((c - crop) ** 2).sum(-1).mean()) / 0.46,
        jitter=np.linalg.norm(np.diff(crop, n=2, axis=0), axis=2).mean() / 0.46,
    )


def run(root, smoke, render, progress):
    from scripts.run_batch04 import summarize

    models, logs = fit_editors(smoke)
    table(root / "editor_train.csv", logs)
    rows = []
    for case in range(10, 20):
        for seed in ([68001] if smoke else [68001, 68002, 68003]):
            box = footage(
                case,
                seed,
                4 if smoke else 64,
                32 if smoke else (1500 if case == 19 else 300),
            )
            paths = edit(box, models)
            for name, crop in paths.items():
                rows.append(
                    dict(case=case, seed=seed, method=name, **metrics(box, crop))
                )
            if seed == 68001:
                samples = {k: v[:, 0] for k, v in paths.items()}
                np.savez_compressed(root / f"V{case}.npz", box=box[:, 0], **samples)
                if render and case == 18:
                    movie(root, box[:, 0], samples)
        progress(1, f"V{case}")
    table(root / "video.csv", rows)
    summarize(rows, root / "video_summary.csv", ["case", "method"])


def movie(root, boxes, paths):
    from PIL import Image, ImageDraw
    import subprocess

    cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1152x432",
        "-r",
        "25",
        "-i",
        "-",
        "-pix_fmt",
        "yuv420p",
        "-vcodec",
        "libx264",
        str(root / "V18.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i, (cx, cy, w, h) in enumerate(boxes):
            frame = Image.new("RGB", (768, 432), "#132736")
            d = ImageDraw.Draw(frame)
            for xx in range(0, 768, 48):
                d.line((xx, 0, xx, 432), fill="#27465b")
            for yy in range(0, 432, 48):
                d.line((0, yy, 768, yy), fill="#27465b")
            bounds = (
                (cx - w / 2) * 768,
                (cy - h / 2) * 432,
                (cx + w / 2) * 768,
                (cy + h / 2) * 432,
            )
            d.ellipse(bounds, fill="#fea952")
            d.rectangle(bounds, outline="#69ece1", width=2)
            canvas = Image.new("RGB", (1152, 432))
            for j, name in enumerate(["source"] + list(paths)):
                tile = frame
                if j:
                    x, y = paths[name][i]
                    tile = frame.crop(
                        (
                            round((x - 0.23) * 768),
                            round((y - 0.23) * 432),
                            round((x + 0.23) * 768),
                            round((y + 0.23) * 432),
                        )
                    )
                tile = tile.resize((384, 216))
                d = ImageDraw.Draw(tile)
                d.rectangle((0, 0, 384, 20), fill="#071723")
                d.text((7, 3), f"{name.upper()}    {i/25:.2f} s", fill="white")
                canvas.paste(tile, (384 * (j % 3), 216 * (j // 3)))
            proc.stdin.write(canvas.tobytes())
    if proc.returncode:
        raise RuntimeError("ffmpeg failed")
