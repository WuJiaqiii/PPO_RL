"""Matched cohorts for control ablations and residual checkpoint selection."""

import csv
from collections import defaultdict
from statistics import mean
import torch
from ..batch17.eval import failures, REASONS
from ..evaluate import write
from .control import Stream, ARMS
from .scene import Motion


@torch.no_grad()
def evaluate(c, base, rows, models, key, device, validation=False):
    """models maps output label to (controller name, optional residual network)."""
    n = c["n"]
    steps, warm = (
        (50 * c["selection_seconds"], 50 * c["selection_warmup"])
        if validation
        else (50 * c["duration"], 50 * c["warmup"])
    )
    if c["short"]:
        steps, warm = c["short"], c["short"] // 3
    per = len(rows) * n
    e = Motion(c, base, rows * len(models), n, key, device, steps)
    levels = torch.tensor(
        [ARMS.index(a) for a, _ in models.values()], device=device
    ).repeat_interleave(per)
    s = Stream(e, c, levels)
    active = [
        (slice(i * per, (i + 1) * per), m)
        for i, (_, m) in enumerate(models.values())
        if m is not None
    ]
    residual = e.u.vel.new_zeros(e.n, 4)
    live = torch.ones_like(e.visible)
    reason = torch.zeros_like(e.age)
    at = torch.full_like(e.age, steps)
    sums = torch.zeros(e.n, 7, device=device)
    peak = torch.zeros(e.n, 3, device=device)
    for i in range(steps):
        x = s.actor()
        for sl, m in active:
            residual[sl] = m(x[sl]).tanh()
        prev = e.ref
        _, bad, _ = s.transition(residual)
        # A failed episode never re-enters the metrics, even during warm-up.
        first = live & bad
        at = torch.where(first, i + 1, at)
        reason = torch.where(first, failures(e, bad), reason)
        peak = torch.where(
            live[:, None],
            torch.maximum(
                peak,
                torch.stack(
                    [
                        (e.ref - prev).norm(dim=1) / e.dt,
                        e.u.vel.norm(dim=1),
                        e.u.rot[:, 2, 2].clamp(-1, 1).acos().rad2deg(),
                    ],
                    1,
                ),
            ),
            peak,
        )
        live = live & ~bad
        if i >= warm:
            center = (e.box[:, :2] - 0.5).norm(dim=1)
            good = live & (e.err < c["tolerance"]) & (center < 0.1)
            sums[:, 0] += good
            sums[:, 1] += live
            sums[:, 2] += torch.where(live, e.err.clamp_max(130.0), 130.0)
            sums[:, 3] += torch.where(live, e.err.square(), 0.0)
            sums[:, 4] += torch.where(live, s.rel_v.square().sum(1), 0.0)
            sums[:, 5] += torch.where(live, e.range - e.gap, 0.0)
            sums[:, 6] += live & (s.action.abs().amax(1) > 0.98)
    h = steps - warm
    count = sums[:, 1].clamp_min(1)
    metrics = dict(
        complete=live,
        success=live & (sums[:, 0] * 10 >= 9 * h),
        score=sums[:, 0] / h,
        penalized_mae=sums[:, 2] / h,
        valid_frames=sums[:, 1],
        position_rmse=(sums[:, 3] / count).sqrt(),
        velocity_rmse=(sums[:, 4] / count).sqrt(),
        range_bias=sums[:, 5] / count,
        saturation=sums[:, 6] / count,
        peak_target_speed=peak[:, 0],
        peak_speed=peak[:, 1],
        peak_tilt_deg=peak[:, 2],
        seconds=at * e.dt,
        failure=reason,
    )
    arr = torch.stack(list(metrics.values()), 1).cpu()
    if not torch.isfinite(arr).all():
        raise FloatingPointError("nonfinite control evaluation")
    out = []
    for i, values in enumerate(arr.tolist()):
        m = dict(zip(metrics, values))
        m["failure"] = REASONS[int(m["failure"])]
        if not m["valid_frames"]:
            for field in ("position_rmse", "velocity_rmse", "range_bias", "saturation"):
                m[field] = ""
        out.append(
            dict(
                model=list(models)[i // per],
                seed=key,
                slot=i % n,
                **rows[(i % per) // n],
                **m
            )
        )
    return out


def quality(rows):
    return {
        k: mean(r[k] for r in rows)
        for k in ("complete", "success", "score", "penalized_mae")
    }


def paired(root, records):
    # Pair by exact trial, never by ordering in a file or by surviving frames.
    index = defaultdict(dict)
    for r in records:
        key = tuple(
            r[k]
            for k in (
                "seed",
                "slot",
                "suite",
                "route",
                "speed",
                "drag",
                "depth",
                "start",
            )
        )
        cohort = index[r["model"]]
        if key in cohort:
            raise ValueError("duplicate trial")
        cohort[key] = r
    out = []
    for name, current in sorted(index.items()):
        reference = name.split("_")[0] if "_" in name else "A7"
        base = index[reference]
        if not current or current.keys() != base.keys():
            raise ValueError("unpaired trial")
        rows = list(current.values())
        change = [
            float(r["success"]) - float(base[k]["success"]) for k, r in current.items()
        ]
        out.append(
            dict(
                model=name,
                reference=reference,
                episodes=len(rows),
                complete=mean(float(r["complete"]) for r in rows),
                success=mean(float(r["success"]) for r in rows),
                gain=change.count(1),
                lost=change.count(-1),
                score=mean(float(r["score"]) for r in rows),
                penalized_mae=mean(float(r["penalized_mae"]) for r in rows),
                tilt_failures=sum(r["failure"] == "tilt" for r in rows),
            )
        )
    write(root / "paired.csv", out)


def summarize(root):
    groups = defaultdict(list)
    for f in sorted(root.glob("episodes_*.csv")):
        with f.open() as src:
            for r in csv.DictReader(src):
                groups[
                    tuple(
                        r[k]
                        for k in (
                            "model",
                            "suite",
                            "route",
                            "speed",
                            "drag",
                            "depth",
                            "start",
                        )
                    )
                ].append(r)
    result = []
    for key, group in sorted(groups.items()):
        row = dict(
            zip(("model", "suite", "route", "speed", "drag", "depth", "start"), key)
        )
        row["episodes"] = len(group)
        for k in (
            "complete",
            "success",
            "score",
            "penalized_mae",
            "position_rmse",
            "velocity_rmse",
            "range_bias",
            "saturation",
            "peak_target_speed",
            "peak_speed",
            "peak_tilt_deg",
        ):
            values = [float(r[k]) for r in group if r[k] != ""]
            row[k] = mean(values) if values else ""
        for why in REASONS[1:]:
            row["fail_" + why] = sum(r["failure"] == why for r in group)
        result.append(row)
    write(root / "summary.csv", result)
    paired(root, (r for g in groups.values() for r in g))
