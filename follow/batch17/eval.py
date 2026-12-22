"""Paired Batch16-compatible evaluation plus failure and clipping diagnostics."""

import csv, json
from collections import defaultdict
from statistics import mean
import torch
from .agent import Signals, geometry, Arm
from ..batch16.eval import grid, trial
from ..large import Wide
from ..evaluate import write

SUITES = (
    "primary",
    "ramp",
    "scan",
    "drag",
    "screen",
    "scale",
    "B",
    "D",
    "long",
    "history",
)
REASONS = (
    "complete",
    "visibility",
    "near",
    "bounds",
    "position",
    "speed",
    "tilt",
    "heading",
    "other",
)


def failures(e, bad):
    conditions = [
        ~e.visible,
        e.range < e.near_limit,
        e.outside,
        e.err > e.error_limit,
        e.u.vel.square().sum(1) > e.max_speed_sq,
        e.u.rot[:, 2, 2] < 0.866,
        e.u.rot[:, 0, 0] < 0.7,
    ]
    code = torch.full_like(e.age, len(REASONS) - 1)
    for i, x in reversed(list(enumerate(conditions, 1))):
        code = torch.where(x, i, code)
    return torch.where(bad, code, 0)


def travel(t, start, duration, initial, final):
    """Continuous position for a linear velocity ramp with constant-speed tails."""
    u = max(0.0, t - start)
    a = min(u, duration)
    return initial * t + (final - initial) * (a * a / (2 * duration) + u - a)


def cases(c, suite):
    if suite == "ramp":
        p = c["ramp"]
        return [
            dict(
                route="line",
                speed=p["initial"],
                final=v,
                start=start,
                profile="clean",
                depth=c["gap"],
                drag=0.1,
            )
            for v in p["final"]
            for start in ("rest", "matched")
        ]
    if suite == "history":
        return [dict(course=i) for i in range(8)]
    return list(grid(c, suite))


def bounds(c, suite):
    if c["short"]:
        return c["short"], c["short"] // 3
    if suite == "validation":
        return 50 * c["selection_seconds"], 50 * c["selection_warmup"]
    if suite == "history":
        return 600, 150
    return 50 * c["long_duration" if suite == "long" else "duration"], 50 * (
        c["B"]["warmup"] if suite == "B" else c["warmup"]
    )


@torch.no_grad()
def episodes(m, c, base, rows, key, device, suite, trace=None):
    steps, w = bounds(c, suite)
    n = c["n"]
    val = suite == "validation"
    if suite == "history":
        old = base["courses"][:8]
        ids = torch.tensor(
            [r["course"] for r in rows], device=device
        ).repeat_interleave(n)
        e = Wide(old, ids, device, key, steps, base["world"])
        tol = torch.tensor([r["promotion"]["tolerance_m"] for r in old], device=device)[
            ids
        ]
    else:
        e = trial(c, base, rows, n, key, device, steps)
        tol = c["tolerance"]
    s = Signals(getattr(m, "arm", Arm()), c)
    live = torch.ones_like(e.visible)
    dead = torch.zeros_like(e.age)
    when = torch.full_like(dead, steps + 1)
    sums = torch.zeros(e.n, 10, device=device)
    tail = min(1500, steps - w)
    time = torch.arange(tail, device=device) * e.dt
    time = time - time.mean()
    ramp = suite == "ramp"
    if ramp:
        p = c["ramp"]
        start, duration = (
            (p["start_s"], p["duration_s"])
            if not c["short"]
            else (steps * e.dt / 3, steps * e.dt / 6)
        )
        final = torch.tensor([r["final"] for r in rows], device=device)[e.ids]
        run = torch.zeros_like(e.age)
        settled = torch.full_like(e.age, steps + 1)
        lag = torch.zeros_like(e.speed)
    trail = []
    o = e.observe()
    a = None
    for i in range(steps):
        raw, scale = geometry(e)
        raw = torch.where(e.position | ~e.visible[:, None], o[:, :3], raw)
        x = s.push(
            o, raw, torch.where(e.position.flatten(), 0.0, scale), e.dt, action=a
        )
        a = m(x).tanh()
        a = torch.where(live[:, None], a, 0.0)
        clip = (raw - s.effective).abs().amax(1) > 1e-4
        if ramp:
            # Wide.track computes s=t*speed. Supply mean speed since t=0, not instantaneous speed.
            now = (i + 1) * e.dt
            e.speed = travel(now, start, duration, p["initial"], final) / now
        old_ref = e.ref
        o, _, bad, _ = e.transition(a)
        first = bad & live
        when = torch.where(first, i + 1, when)
        if not val:
            dead = torch.where(first, failures(e, bad), dead)
        live = live & ~bad
        center = (e.box[:, :2] - 0.5).norm(dim=1)
        good = live & (e.err < tol) & (center < 0.1)
        gap = e.range - e.gap
        if ramp and now >= start:
            lag = torch.where(live, torch.maximum(lag, gap), lag)
        if ramp and now >= start + duration:
            dv = e.u.vel[:, 0] - final
            run = torch.where(live & (dv.abs() <= 0.2), run + 1, 0)
            settled = torch.where((run >= 50) & (settled > steps), i + 1, settled)
        if i >= w:
            # Penalize the entire failed tail without dropping short episodes.
            sq = torch.where(live, e.err.square(), 0.0)
            sums[:, 0] += good
            sums[:, 1] += live
            sums[:, 2] += sq
            sums[:, 3] += torch.where(live, e.err.clamp_max(130), 130.0)
            if not val:
                sums[:, 4] += clip & live
                sums[:, 5] += torch.where(live, e.u.vel.norm(dim=1), 0.0)
                sums[:, 6] += live & (a.abs().amax(1) > 0.98)
                sums[:, 7] += live & (center >= 0.1)
                if i >= steps - tail:
                    sums[:, 8] += torch.where(live, gap, 0.0)
                    sums[:, 9] += torch.where(live, gap * time[i - steps + tail], 0.0)
        if trace is not None and i % 10 == 0:
            trail.append(
                torch.stack(
                    [
                        e.err,
                        center,
                        gap,
                        live,
                        clip,
                        *e.u.vel.unbind(1),
                        *((e.ref - old_ref) / e.dt).unbind(1),
                        *e.u.pos.unbind(1),
                        *e.ref.unbind(1),
                        *a.unbind(1),
                        e.u.rot[:, 2, 2],
                        e.u.rot[:, 0, 0],
                    ],
                    1,
                )[::n].clone()
            )
    if not torch.isfinite(sums).all():
        raise FloatingPointError("nonfinite evaluation")
    h = steps - w
    score = sums[:, 0] / h
    if val:
        return dict(
            complete=float(live.float().mean()),
            score=float(score.mean()),
            error=float(sums[:, 3].mean() / h),
        )
    if trace is not None:
        import numpy as np

        tmp = trace.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(
                f,
                data=torch.stack(trail).cpu().numpy(),
                hz=5,
                cases=np.array([json.dumps(k, sort_keys=True) for k in rows]),
                columns=np.array(
                    "position_error center range_bias live clip vx vy vz ref_vx ref_vy ref_vz x y z ref_x ref_y ref_z thrust roll pitch yaw r22 r00".split()
                ),
            )
        tmp.replace(trace)
    count = sums[:, 1].clamp_min(1)
    result = dict(
        score=score,
        success=live & (sums[:, 0] * 10 >= 9 * h),
        complete=live,
        penalized_mae=sums[:, 3] / h,
        valid_frames=sums[:, 1],
        failure=dead,
        failure_s=when * e.dt,
        tail_bias_m=sums[:, 8] / tail,
        tail_slope_mps=sums[:, 9] / time.square().sum().clamp_min(1.0e-9),
        rmse_m=(sums[:, 2] / count).sqrt(),
        clip=sums[:, 4] / count,
        speed_mps=sums[:, 5] / count,
        saturated=sums[:, 6] / count,
        off_center=sums[:, 7] / count,
    )
    if ramp:
        result.update(
            response_s=(settled - 49) * e.dt - (start + duration),
            peak_lag_m=lag,
            responded=settled <= steps,
        )
    out = []
    for j, v in enumerate(torch.stack(list(result.values()), 1).cpu().tolist()):
        r = dict(zip(result, v))
        if not r["valid_frames"]:
            for k in ("rmse_m", "clip", "speed_mps", "saturated", "off_center"):
                r[k] = None
        if not r["complete"]:
            r.update(tail_bias_m=None, tail_slope_mps=None)
        else:
            r["failure_s"] = None
        if ramp:
            if not r["responded"]:
                r["response_s"] = None
            if not r["complete"]:
                r["peak_lag_m"] = None
        r["failure"] = REASONS[int(r["failure"])]
        out.append(
            dict(
                case=json.dumps(rows[j // n], sort_keys=True, separators=(",", ":")),
                slot=j % n,
                **r,
            )
        )
    return out


def stats(rows):
    out = {"n": len(rows)}
    metrics = (
        "score success complete penalized_mae rmse_m clip speed_mps saturated off_center "
        "tail_bias_m tail_slope_mps failure_s responded response_s peak_lag_m"
    )
    for k in metrics.split():
        vals = [float(r[k]) for r in rows if r.get(k)]
        out[k] = mean(vals) if vals else None
        if k == "tail_bias_m":
            out["abs_tail_bias_m"] = mean(map(abs, vals)) if vals else None
        if k in ("tail_bias_m", "rmse_m"):
            out["n_" + k] = len(vals)
    for k in REASONS[1:]:
        out["n_" + k] = sum(r["failure"] == k for r in rows)
    return out


def summarize(root):
    summary = []
    scenes = []
    pairs = []
    by_start = []
    for split in sorted((root / "bench").glob("*")):
        for suite in SUITES:
            data = defaultdict(dict)
            for path in sorted(split.glob("*/*/" + suite + "_*.csv")):
                seed, name = path.parent.parent.name, path.parent.name
                key = path.stem.split("_")[1]
                rows = data[seed, name]
                with path.open() as f:
                    for r in csv.DictReader(f):
                        idx = (key, r["case"], r["slot"])
                        if idx in rows:
                            raise ValueError(f"duplicate {path} {idx}")
                        rows[idx] = r
            for (seed, name), rows in data.items():
                meta = dict(
                    split=split.name,
                    suite=suite,
                    train_seed=seed,
                    model=name,
                    step=next(iter(rows.values()))["step"],
                )
                summary.append(dict(**meta, **stats(rows.values())))
                groups = defaultdict(list)
                for r in rows.values():
                    groups[r["case"]].append(r)
                for case, g in groups.items():
                    scenes.append(dict(**meta, case=case, **stats(g)))
                starts = defaultdict(list)
                for case, g in groups.items():
                    key = json.loads(case).get("start")
                    if key:
                        starts[key].extend(g)
                for key, g in starts.items():
                    by_start.append(dict(**meta, start=key, **stats(g)))
                suffix = name.partition("-")[2]
                for (t, ref), ctrl in data.items():
                    if name == ref or (
                        t != "frozen"
                        and not (
                            t == "control"
                            and name.partition("-")[0] == ref.partition("-")[0]
                        )
                        and (t != seed or ref.partition("-")[2] != suffix)
                    ):
                        continue
                    if rows.keys() != ctrl.keys():
                        continue

                    def diff(k):
                        return mean(
                            float(r[k]) - float(ctrl[i][k]) for i, r in rows.items()
                        )

                    pairs.append(
                        dict(
                            **meta,
                            baseline=ref,
                            n=len(rows),
                            score_pp=100 * diff("score"),
                            success_pp=100 * diff("success"),
                            complete_pp=100 * diff("complete"),
                            penalized_mae_delta=diff("penalized_mae"),
                        )
                    )
    for name, table in [
        ("overall", summary),
        ("scenes", scenes),
        ("paired", pairs),
        ("starts", by_start),
    ]:
        if table:
            write(root / (name + ".csv"), table)
    print(root, len(summary), "summaries,", len(pairs), "pairs", flush=True)
