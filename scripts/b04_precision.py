"""Single-vehicle, fixed-origin precision study only. No image input."""

import torch
from torch import nn
from scripts.run_position_hold import Policy, Hold, exp_so3, collect, update, save
from scripts.batch03_hold import Mixed
from scripts.run_batch02 import table


class Precision(Policy):
    def __init__(self, arm, base):
        super().__init__("scratch")
        self.load_state_dict(base.state_dict())
        self.arm = arm
        if arm == "P3":
            self.seq = nn.GRU(13, 16, batch_first=True)
        if arm in ("P1", "P2", "P3"):
            self.extra = nn.Linear({"P1": 3, "P2": 52, "P3": 16}[arm], 4, bias=False)
            nn.init.zeros_(self.extra.weight)

    def forward(self, x):
        mean = super().forward(x[:, :13])
        if not hasattr(self, "extra"):
            return mean
        feat = x[:, 13:]
        if self.arm == "P3":
            feat = self.seq(feat.reshape(-1, 4, 13))[1][0]
        return mean + self.extra(feat)

    def value(self, x, p):
        return super().value(x[:, :13], p)


class Memory:
    def __init__(self, x, arm):
        self.arm = arm
        self.hist = x.repeat(1, 4)
        self.area = torch.zeros_like(x[:, :3])

    def advance(self, x):
        self.hist = torch.cat((self.hist[:, 13:], x), 1)
        self.area = (self.area + 0.02 * x[:, :3]).clamp(-1, 1)

    def reset(self, mask, x):
        self.hist = torch.where(mask[:, None], x.repeat(1, 4), self.hist)
        self.area = torch.where(mask[:, None], 0.0, self.area)

    def pack(self, x):
        if self.arm == "P1":
            return torch.cat((x, self.area), 1)
        if self.arm in ("P2", "P3"):
            return torch.cat((x, self.hist), 1)
        return x


class Training:
    def __init__(self, n, d, key, h, arm):
        self.mix = Mixed(n, d, key, h)
        self.memory = Memory(self.mix.observe(), arm)

    def observe(self):
        return self.memory.pack(self.mix.observe())

    def privileged(self):
        return self.mix.privileged()

    def reset(self, mask):
        self.mix.reset(mask)
        self.memory.reset(mask, self.mix.observe())

    def transition(self, a):
        x, r, b, end = self.mix.transition(a)
        self.memory.advance(x)
        if self.memory.arm == "P4":
            error = self.mix.env.observe()[:, :3].norm(dim=1)
            r = r - 0.25 * (error / 0.1).clamp(max=1)
        return self.memory.pack(x), r, b, end


@torch.no_grad()
def evaluate(models, case, seed, n, h, d, output=None, observer=None):
    # Same initialization and random stream as Batch03 for R00, R01, R09.
    g = torch.Generator(device=d).manual_seed(seed + 10000)

    def rand(k):
        return 2 * torch.rand(n, k, device=d, generator=g) - 1

    # R11 shares R09 initial states, noise and gust; add independent correlated drift.
    sequence = case == 12
    if sequence and h != 1500:
        raise ValueError("R12 requires 30 s")
    requested = case
    extra_drift = case in (11, 13, 14, 15, 16, 17, 18)
    if requested == 19:  # R09 without the constant term, retain gust and paired draws
        case = 9
    if extra_drift:
        case = 9
        extra_gen = torch.Generator(device=d).manual_seed(seed + 70000)
    count = len(models)
    e = Hold(n * count, d, seed, 2, h)
    u = e.u
    # Draw the same numbers even for removed factors.
    if requested == 17:
        rand(3), rand(3), rand(3)
    elif case == 9:
        u.pos[:n] = e.ref + 0.95 * rand(3)
        u.rot[:n] = exp_so3(0.22 * rand(3), e._eye[:n])
        u.vel[:n] = 0.45 * rand(3)
    if requested == 16:
        rand(1), rand(1), rand(1)
    elif case in (6, 9):
        u.drag[:n] = 0.1 + 0.04 * rand(1).flatten()
        u.tau_rate[:n] = 0.12 + 0.06 * rand(1).flatten()
        u.tau_thrust[:n] = 0.12 + 0.06 * rand(1).flatten()
    for k, v in vars(u).items():
        setattr(u, k, v[:n].repeat((count,) + (1,) * (v.ndim - 1)))
    force = rand(3)
    force[:, 2] = 0
    force = nn.functional.normalize(force).repeat(count, 1)
    obs = e.observe()
    lag = prev = obs
    mem = [
        Memory(x, getattr(m, "arm", "P0"))
        for m, x in zip(models.values(), obs.chunk(count))
    ]
    dead = torch.zeros_like(e.failed)
    records = []
    traces = []
    drift = 0.0
    import math

    for t in range(h):
        if sequence:
            case = (0, 1, 3, 9, 0)[t // 300]
        x = lag if case in (5, 8, 9) and requested != 13 else obs
        if case in (4, 7, 9):
            x = x.clone()
            x[:, :6] += (0.0 if requested == 14 else 0.015) * rand(6).repeat(count, 1)
        acts = []
        for m, b, z in zip(models.values(), mem, x.chunk(count)):
            if t:
                b.advance(z)
            else:
                b.reset(torch.ones_like(z[:, 0], dtype=torch.bool), z)
            acts.append(m(b.pack(z)).tanh())
        a = torch.cat(acts)
        mag = 0.2 if requested not in (18, 19) and case in (1, 7, 8, 9, 10) else 0.0
        if case == 2:
            mag = 0.2 * math.sin(2 * math.pi * t / 150)
        if case == 3:
            drift = 0.94 * drift + 0.1 * rand(1).repeat(count, 1)
            mag = drift.clamp(-0.4, 0.4)
        if (
            requested != 15
            and case == 9
            and (100 <= t < 125 or (sequence and 1000 <= t < 1025))
        ):
            mag += 0.75
        if extra_drift:
            innovation = 2 * torch.rand(n, 1, device=d, generator=extra_gen) - 1
            drift = 0.94 * drift + 0.1 * innovation.repeat(count, 1)
            mag = mag + drift.clamp(-0.4, 0.4)
        u.vel += force * (0.02 * mag)
        nxt, _, bad, _ = e.transition(a)
        prev, lag = obs, prev
        obs = torch.where(dead[:, None], obs, nxt)
        dead |= bad
        p, v, r = [w.norm(dim=1) for w in obs[:, :9].chunk(3, 1)]
        records.append(
            torch.stack([p, v, r, dead.float(), u.rot[:, 2, 2], a.square().mean(1)], 1)
        )
        traces.append(obs[::n, :3])
    case = requested
    x = torch.stack(records)
    if not torch.isfinite(x[:, :, :3]).all():
        raise FloatingPointError("Nonfinite audit")
    rows = []
    for j, name in enumerate(models):
        y = x[:, j * n : (j + 1) * n]
        if observer is not None:
            observer(name, y[:, :, :4].cpu().numpy())
        p, v, r, failed, cosine, power = y.unbind(2)
        live = failed[-1] == 0
        good = (p < 0.1) & (v < 0.1) & (r < 0.087)
        before = torch.cat((torch.ones_like(failed[:1]), 1 - failed[:-1]), 0).bool()
        end = p[-1]
        row = dict(
            method=name,
            case=case,
            seed=seed,
            n=n,
            seconds=h / 50,
            stable=(good[-50:].all(0) & live).float().mean(),
            failed=failed[-1].mean(),
            rmse_m=p.square().mean().sqrt(),
            final_m=end.mean(),
            peak_m=p.max(),
            peak_tilt_deg=torch.rad2deg(torch.acos(cosine[before].clamp(-1, 1))).max(),
            action_rms=power[before].mean().sqrt(),
            speed_max=v.max(),
            pass5=((end <= 0.05) & live).float().mean(),
            exit_count=failed[-1].sum(),
        )
        for q in [50, 90, 95, 99]:
            row[f"p{q}_m"] = torch.quantile(end, q / 100)
        for sec in [1, 5, 10]:
            row[f"tail{sec}_m"] = p[-50 * sec :].mean() if h >= 50 * sec else None
        for cm in [1, 2, 5, 10]:
            row[f"time{cm}cm"] = ((p <= cm / 100) & (failed == 0)).float().mean()
        for k, axis in enumerate("ned"):
            row[f"bias_{axis}"] = (
                obs[j * n : (j + 1) * n, k][live].mean() if live.any() else None
            )
        rows.append({k: float(v) if torch.is_tensor(v) else v for k, v in row.items()})
        if output:
            import numpy as np

            np.savez_compressed(
                output / f"R{case:02}_{seed}_{name}.npz",
                example=torch.stack(traces)[:, j].cpu().numpy(),
                final=end.cpu().numpy(),
                first_exit=np.where(
                    live.cpu().numpy(), -1, (failed.argmax(0).cpu().numpy() + 1) / 50
                ),
                mean=p.mean(1).cpu().numpy(),
            )
    return rows


def baselines(root, d):
    from scripts.hold_audit import load_models

    result = load_models(
        [root / f"{k}71/best_L2.pt" for k in ("scratch", "feedback")], d
    )
    for name in (
        "transfer_scratch_101",
        "transfer_feedback_102",
        "transfer_feedback_103",
    ):
        ck = torch.load(
            root / "b03_train" / name / "best.pt", map_location="cpu", weights_only=True
        )
        m = Policy("scratch")
        m.load_state_dict(ck["model"])
        result[name] = m.to(d).eval()
    return result


def score(vals, precision):
    # P0 and P5 select from one trajectory to isolate checkpoint selection.
    safety = -sum(v["failed"] for v in vals)
    rate = min(v["stable"] for v in vals)
    error = -sum(
        v["tail1_m"] if v["tail1_m"] is not None else v["final_m"] for v in vals
    )
    return (
        (safety, min(rate, 0.95), error, rate)
        if precision
        else (safety, rate, -sum(v["rmse_m"] for v in vals))
    )


def fit(folder, arm, seed, base, device, c, progress):
    folder.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    m = Precision(arm, base).to(device)
    other = [p for k, p in m.named_parameters() if not k.startswith("critic.")]
    opt = torch.optim.Adam(
        [dict(params=other, lr=0.00003), dict(params=m.critic.parameters(), lr=0.001)]
    )
    history = []
    best = {}
    latest = folder / "latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=True)
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        history, best = ck["history"], ck["best"]
        progress(len(history), folder.name + " resumed")
    for i in range(len(history) + 1, c["updates"] + 1):
        key = 2000000 + seed * 10000 + i
        torch.manual_seed(key)
        env = Training(c["n"], device, key, c["steps"], arm)
        batch, reward, fail = collect(env, m, c["steps"])
        log = dict(step=i, reward=reward, failures=fail, **update(m, opt, batch, c))
        for case in [0, 1, 9]:
            for k in ("failed", "stable", "final_m", "pass5"):
                log[f"R{case}_{k}"] = ""
        if i % c["interval"] == 0 or i == c["updates"]:
            vals = []
            for case in (0, 1, 9):
                v = evaluate({arm: m}, case, 95001, c["val_n"], c["steps"], device)[0]
                vals.append(v)
                for k in ("failed", "stable", "final_m", "pass5"):
                    log[f"R{case}_{k}"] = v[k]
            for label in ([arm, "P5"] if arm == "P0" else [arm]):
                rank = score(vals, label == "P5")
                if label not in best or rank > best[label]:
                    best[label] = rank
                    save(
                        folder / f"{label}.pt",
                        dict(step=i, arm=arm, model=m.state_dict()),
                    )
        history.append(log)
        save(
            latest,
            dict(
                model=m.state_dict(), opt=opt.state_dict(), history=history, best=best
            ),
        )
        table(folder / "train.csv", history)
        progress(1, folder.name)
    return best


def restore(path, base, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = Precision(ck["arm"], base)
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck["step"]
