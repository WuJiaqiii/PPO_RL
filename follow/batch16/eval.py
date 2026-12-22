"""Batch16 paired episodes. Ground truth is used for scoring only."""

import json, math
import torch
from ..b15_env import Trials, cases
from .agent import History
from ..large import Wide
from ..evaluate import simulate, TASKS, report


def grid(c, suite):
    if suite in ("B", "D", "long"):
        yield from cases(c, suite)
    elif suite == "scale":
        for r in ("line", "circle", "tour"):
            for b in [-0.2, -0.1, -0.05, 0, 0.05, 0.1, 0.2]:
                yield dict(route=r, profile="bias", bias=b)
            for p in ("walk", "mixed", "drift", "jitter"):
                yield dict(route=r, profile=p)
    elif suite in ("scan", "primary", "screen", "drag", "validation"):
        routes = ["line", "tour"]
        speeds = c["scan"] if suite in ("scan", "drag") else c["primary"]
        profiles = ["clean"]
        if suite == "screen":
            routes += ["circle"]
            speeds = c["screen"]
            profiles += ["minus", "plus"]
        if suite == "validation":
            speeds = [2.0, 2.5, 3.0]
        for route in routes:
            for speed in speeds:
                for start in ("rest", "matched"):
                    for drag in (c["drag"] if suite == "drag" else [0.1]):
                        for p in profiles:
                            yield dict(
                                route=route,
                                profile=p,
                                speed=speed,
                                depth=c["gap"],
                                start=start,
                                drag=drag,
                            )
    else:
        raise ValueError(suite)


def trial(c, base, rows, n, seed, device, h):
    e = Trials(c, base, rows, n, seed, device, h)
    if "start" in rows[0]:
        # Trials reserves speed zero for random draws. Here zero is a real test point.
        def col(k):
            return torch.tensor([float(x[k]) for x in rows], device=device)[e.ids]

        e.speed = col("speed")
        e.u.drag = col("drag")
        matched = torch.tensor([x["start"] == "matched" for x in rows], device=device)[
            e.ids
        ]
        e.u.vel = torch.where(
            matched[:, None],
            (e.route(torch.full_like(e.speed, e.dt)) - e.ref) / e.dt,
            0.0,
        )
    return e


def actor_input(m, hist):
    return hist.actor(getattr(getattr(m, "spec", None), "history", False))


@torch.no_grad()
def episodes(m, c, base, rows, seed, device, suite, short, trace=None):
    n = c["n"]
    duration = c["long_duration"] if suite == "long" else c["duration"]
    warm = c["B"]["warmup"] if suite == "B" else c["warmup"]
    steps, w = (int(duration * 50), int(warm * 50))
    if suite == "validation":
        steps, w = 1500, 500
    if short:
        steps, w = short, short // 3
    e = trial(c, base, rows, n, seed, device, steps)
    hist = History(e.observe())
    # Allocate one batch at a time. Validation needs only three fields.
    val = suite == "validation"
    buf = torch.empty((steps, e.n, 3 if val else 21), device=device)
    for i in range(steps):
        x = actor_input(m, hist)
        linear = m.linear(x[:, :13])
        nn = m.actor(x)
        a = (linear + nn).tanh()
        prev = e.err
        if not val:
            fx, fy, size = e.projection
            b = e.sensed
            z = size / ((b[:, 2] / fx + b[:, 3] / fy) * 0.5)
            raw = torch.stack(
                [e.gap - z, (0.5 - b[:, 0]) * z / fx, (0.5 - b[:, 1]) * z / fy], 1
            )
            clip = (raw - x[:, :3]).abs().amax(1) > 1e-4
        obs, r, bad, _ = e.transition(a)
        hist.advance(obs, a)
        values = [e.err, (e.box[:, :2] - 0.5).norm(dim=1), bad]
        if not val:
            l = linear.norm(dim=1)
            u = nn.norm(dim=1)
            fail = torch.where(
                ~e.visible,
                1,
                torch.where(
                    e.range < e.near_limit,
                    2,
                    torch.where(
                        e.outside,
                        3,
                        torch.where(
                            e.err > e.error_limit,
                            4,
                            torch.where(
                                e.u.vel.norm(dim=1) > base["world"]["speed_limit"], 5, 6
                            ),
                        ),
                    ),
                ),
            )
            values.extend(
                [
                    e.range - e.gap,
                    e.u.vel.norm(dim=1),
                    clip,
                    l,
                    u,
                    1 - (linear + nn).norm(dim=1) / (l + u).clamp_min(1e-8),
                    (a.abs() > 0.98).any(1),
                    r,
                    -0.25 * (e.err / 3).square().log1p(),
                    0.2 * ((prev - e.err) / e.dt).clamp(-6, 6),
                    -0.02 * a.square().sum(1),
                    -3 * obs[:, 6:9].square().sum(1),
                    -15 * bad,
                    fail,
                    *a.unbind(1),
                ]
            )
        buf[i] = torch.stack(values, 1)
        if (i + 1) % 5000 == 0:
            print("  ticks", i + 1, "/", steps, flush=True)
    if not torch.isfinite(buf).all():
        raise FloatingPointError("nonfinite rollout")
    live = buf[:, :, 2].cummax(0).values == 0
    pos = buf[:, :, 0] < c["tolerance"]
    center = buf[:, :, 1] < 0.1
    good = live & pos & center
    score = good[w:].float().mean(0)
    if val:
        return float(score.mean())
    if trace is not None:
        # One representative slot per case at 5 Hz, including post-failure flags.
        import numpy as np

        tmp = trace.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(
                f,
                trace=buf[::10, ::n].cpu().numpy(),
                live=live[::10, ::n].cpu().numpy(),
                cases=np.array([json.dumps(row, sort_keys=True) for row in rows]),
                columns=np.array(
                    "error center bad signed_range speed clip linear residual cancellation saturated reward position progress effort tilt failure_cost reason thrust roll pitch yaw".split()
                ),
            )
        tmp.replace(trace)
    # Reduce after copying small column groups. Never drop failures from success denominators.
    tick = torch.arange(1, steps + 1, device=device)[:, None]
    first = lambda mask: torch.where(mask, tick, steps + 1).amin(0)
    entered = first(good)
    streak = tick - torch.where(good, 0, tick).cummax(0).values
    sustained = first(streak >= 100)
    valid = live[w:]
    count = valid.sum(0)

    def avg(x):
        return torch.where(valid, x[w:], 0.0).sum(0) / count.clamp_min(1)

    def fraction(mask):
        return mask[w:].float().mean(0)

    tail = min(steps - w, 1500)
    late = buf[-tail:, :, 3]
    time = torch.arange(tail, device=device) * 0.02
    time -= time.mean()
    slope = (late * time[:, None]).sum(0) / time.square().sum().clamp_min(1e-8)
    failed = first(~live)
    reasons = buf[
        (failed - 1).clamp_max(steps - 1), torch.arange(e.n, device=device), 16
    ]
    cols = dict(
        complete=live[-1],
        success=live[-1] & (good[w:].sum(0) * 10 >= 9 * (steps - w)),
        score=score,
        entered=entered <= steps,
        first_good_s=entered / 50,
        first_2s_start=(sustained - 99) / 50,
        longest_s=streak.amax(0) / 50,
        post_entry_score=good.sum(0) / (steps - entered + 1).clamp_min(1),
        position_only=fraction(live & ~pos & center),
        center_only=fraction(live & pos & ~center),
        both=fraction(live & ~pos & ~center),
        dead_fraction=fraction(~live),
        failure=torch.where(live[-1], 0, reasons),
        abs_tail_bias_m=late.mean(0).abs(),
        tail_bias_m=late.mean(0),
        tail_slope_mps=slope,
        valid_frames=count,
        rmse_m=avg(buf[:, :, 0].square()).sqrt(),
        center=avg(buf[:, :, 1]),
        depth_m=e.initial_depth,
        cruise=e.speed,
    )
    for j, key in enumerate(
        "signed_range_m speed_mps clip linear residual cancellation saturated reward position progress effort tilt failure_cost".split(),
        3,
    ):
        if key in ("reward", "position", "progress", "effort", "tilt", "failure_cost"):
            # Include the first terminal penalty even when the episode ends in warmup.
            cols[key] = torch.where(tick <= failed, buf[:, :, j], 0.0).sum(
                0
            ) / failed.clamp_max(steps)
        else:
            cols[key] = avg(buf[:, :, j])
    cols["action_delta"] = avg(
        torch.cat(
            [torch.zeros_like(buf[:1, :, 0]), buf[:, :, 17:].diff(dim=0).norm(dim=2)]
        )
    )
    # Exact empirical P95 on valid samples only.
    ordered = buf[w:, :, 0].masked_fill(~valid, float("inf")).sort(0).values
    cols["p95_m"] = ordered.gather(
        0, ((count * 95 + 99) // 100 - 1).clamp_min(0)[None]
    )[0]
    data = torch.stack(list(cols.values()) + [sustained], 1).cpu().tolist()
    result = []
    for j, values in enumerate(data):
        row = dict(zip(cols, values))
        if not row["entered"]:
            row.update(first_good_s=None, post_entry_score=None)
        if values[-1] > steps:
            row["first_2s_start"] = None
        if not row["complete"]:
            row.update(tail_bias_m=None, abs_tail_bias_m=None, tail_slope_mps=None)
        if not row["valid_frames"]:
            for k in list(cols)[list(cols).index("rmse_m") :]:
                if k not in (
                    "depth_m",
                    "cruise",
                    "reward",
                    "position",
                    "progress",
                    "effort",
                    "tilt",
                    "failure_cost",
                ):
                    row[k] = None
        result.append(
            dict(
                case=json.dumps(rows[j // n], sort_keys=True, separators=(",", ":")),
                slot=j % n,
                **row,
            )
        )
    return result


class Near:
    def __init__(self, m):
        self.m = m
        self.hist = None

    def __call__(self, o):
        if self.hist is None:
            self.hist = History(o)
        else:
            self.hist.advance(o, self.a)
        self.a = self.m(actor_input(self.m, self.hist))
        return self.a


@torch.no_grad()
def regression(m, c, base, seed, dev, suite, smoke):
    n = c["n"]
    if suite == "near":
        for name, x in simulate(Near(m), list(TASKS), n, seed, dev, smoke):
            for r in report(x, 0 if smoke else 250):
                yield dict(case=name, success=r["pass30"], score=r["score30"], **r)
        return
    h, w = (10, 2) if smoke else (600, 150)
    ids = torch.arange(8, device=dev).repeat_interleave(n)
    e = Wide(base["courses"][:8], ids, dev, seed, h, base["world"])
    tol = torch.tensor(
        [a["promotion"]["tolerance_m"] for a in base["courses"][:8]], device=dev
    )[ids]
    policy = Near(m)
    live = torch.ones_like(e.visible)
    hits = torch.zeros_like(ids)
    sq = torch.zeros_like(e.err)
    obs = e.observe()
    for i in range(h):
        obs, _, bad, _ = e.transition(policy(obs).tanh())
        live &= ~bad
        if i >= w:
            hits += live & (e.err < tol) & ((e.box[:, :2] - 0.5).norm(dim=1) < 0.1)
            sq += torch.where(live, e.err, 2.0).square()
    for j, (end, k, error) in enumerate(torch.stack([live, hits, sq], 1).tolist()):
        yield dict(
            case=f"C{j//n+1:02}",
            slot=j % n,
            complete=end,
            score=k / (h - w),
            success=int(end and k * 10 >= 9 * (h - w)),
            rmse_m=math.sqrt(error / (h - w)),
        )
