"""Frozen policy audit for the fixed-origin simulator only."""

from collections import deque
import torch
from scripts.run_position_hold import Hold, Policy, exp_so3


def load_models(paths, device):
    models = {}
    for path in paths:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        label = ck["config"]["init"] + str(ck["config"]["seed"])
        if label in models or ck["config"]["smoke"]:
            raise ValueError("Need unique non-smoke checkpoints")
        model = Policy("scratch")
        model.load_state_dict(ck["model"])
        models[label] = model.to(device).eval()
    return models


@torch.no_grad()
def audit(models, case, seed, n, steps, device, recorder=None):
    # Duplicate the exact same initial states and disturbances across policies.
    gen = torch.Generator(device=device).manual_seed(seed + 10000)

    def rand(k):
        return 2 * torch.rand(n, k, device=device, generator=gen) - 1

    count = len(models)
    env = Hold(n * count, device, seed, 2, steps)
    u = env.u
    if case in (1, 8):
        u.pos[:n] = env.ref + rand(3) * 0.95
    if case in (2, 8):
        u.rot[:n] = exp_so3(rand(3) * 0.22, env._eye[:n])
        u.vel[:n] = rand(3) * 0.45
    if case in (5, 8):
        u.drag[:n] = 0.1 + 0.04 * rand(1).flatten()
        u.tau_rate[:n] = 0.12 + 0.06 * rand(1).flatten()
        u.tau_thrust[:n] = 0.12 + 0.06 * rand(1).flatten()
    for key, v in vars(u).items():
        setattr(u, key, v[:n].repeat((count,) + (1,) * (v.ndim - 1)))
    force = rand(3)
    force[:, 2] = 0
    force = force / force.norm(dim=1, keepdim=True).clamp_min(1e-6)
    force = force.repeat(count, 1)
    obs = env.observe()
    history = deque([obs] * 3, maxlen=3)
    failed = torch.zeros(n * count, dtype=torch.bool, device=device)
    tail = deque(maxlen=50)
    sse = torch.zeros_like(failed, dtype=torch.float32)
    trace = []
    for t in range(steps):
        read = obs
        if case in (6, 8):
            read = history[0].clone()
            read[:, :6] += 0.015 * rand(6).repeat(count, 1)
        action = torch.cat(
            [m(x).tanh() for m, x in zip(models.values(), read.chunk(count))]
        )
        acc = 0.2 if case in (3, 8) else 0.0
        if case in (4, 8) and 100 <= t < 125:
            acc += 0.75
        if acc:
            u.vel += force * (env.dt * acc)
        nxt, _, bad, _ = env.transition(action)
        if recorder is not None:
            recorder(env, nxt, action, bad)
        obs = torch.where(failed[:, None], obs, nxt)
        history.append(obs)
        failed |= bad
        p, v, r = [x.norm(dim=1) for x in obs[:, :9].chunk(3, 1)]
        sse += p.square()
        tail.append((p < 0.1) & (v < 0.1) & (r < 0.087))
        trace.append(obs[::n, :3])
    if not torch.isfinite(sse).all():
        raise FloatingPointError("invalid position")
    stable = torch.stack(list(tail)).all(0) & ~failed
    rows = []
    for i, name in enumerate(models):
        sl = slice(i * n, (i + 1) * n)
        rows.append(
            dict(
                method=name,
                stable=stable[sl].float().mean().item(),
                failed=failed[sl].float().mean().item(),
                rmse_m=(sse[sl].mean() / steps).sqrt().item(),
                final_m=p[sl].mean().item(),
                p95_final_m=torch.quantile(p[sl], 0.95).item(),
            )
        )
    return rows, torch.stack(trace).cpu().numpy()
