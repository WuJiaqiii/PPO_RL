"""Paired Batch19 regression and an independent, crossed start-depth sweep."""

from itertools import product
import torch
from follow.batch19.motion import Campaign
from follow.batch17.eval import failures, REASONS
from .approach import Approach, ARMS


def setup(c, base, split, seed, device):
    p = c["campaign"]
    depths = [None] if split == "regression" else c["approach"]["depths"]
    blocks = list(product(ARMS, depths))
    e = Campaign(c, base, p["families"] + p["unseen"], seed, device, blocks)
    if split == "sweep":
        depth = torch.tensor(
            [float(d) for _, d in blocks], device=device
        ).repeat_interleave(e.n // len(blocks))
        shift = e.u.pos - e.ref
        shift[:, 0] = e.gap - depth
        shift[:, 1:] *= (depth / e.initial_depth)[:, None]
        e.u.pos = e.ref + shift
        e.initial_depth = depth
        e.measure()
    return e, blocks


@torch.no_grad()
def simulate(c, base, split, seed, device):
    e, blocks = setup(c, base, split, seed, device)
    policy = Approach(c, e, blocks)
    warm = c["campaign"]["warmup_s"] * 50
    h = e.horizon - warm
    live = torch.ones_like(e.visible)
    reason = torch.zeros_like(e.age)
    when = torch.full_like(e.age, e.horizon)
    streak = torch.zeros_like(e.age)
    acquired = torch.zeros_like(e.age)
    peak = torch.zeros(e.n, 2, device=device)
    sums = torch.zeros(e.n, 6, device=device)
    for i in range(e.horizon):
        bad = policy.step()
        first = live & bad
        when = torch.where(first, i + 1, when)
        reason = torch.where(first, failures(e, bad), reason)
        peak = torch.where(
            live[:, None],
            torch.maximum(
                peak,
                torch.stack(
                    [
                        e.u.vel.norm(dim=1),
                        e.u.rot[:, 2, 2].clamp(-1, 1).acos().rad2deg(),
                    ],
                    1,
                ),
            ),
            peak,
        )
        live = live & ~bad
        center = (e.box[:, :2] - 0.5).norm(dim=1)
        good = live & (e.err < c["tolerance"]) & (center < 0.1)
        streak = torch.where(good, streak + 1, 0)
        acquired = torch.where((acquired == 0) & (streak >= 50), i + 1, acquired)
        if i + 1 == warm:
            sums[:, 4] = torch.where(live, e.err, 130.0)
        if i >= warm:
            sums[:, 0] += good
            sums[:, 1] += live
            sums[:, 2] += torch.where(live, e.err.square(), 0.0)
            sums[:, 3] += torch.where(live, e.err.clamp_max(130.0), 130.0)
            sums[:, 5] += (~good) & (acquired > 0)
    metrics = dict(
        complete=live,
        success=live & (10 * sums[:, 0] >= 9 * h),
        score=sums[:, 0] / h,
        valid_frames=sums[:, 1],
        position_rmse=(sums[:, 2] / sums[:, 1].clamp_min(1)).sqrt(),
        penalized_mae=sums[:, 3] / h,
        peak_speed=peak[:, 0],
        peak_tilt=peak[:, 1],
        seconds=when * e.dt,
        failure=reason,
        acquired_s=acquired * e.dt,
        acquired_by_warmup=(acquired > 0) & (acquired <= warm),
        error_at_warmup=sums[:, 4],
        bad_after_acquired_s=sums[:, 5] * e.dt,
    )
    arr = torch.stack(list(metrics.values()), 1).cpu()
    if not torch.isfinite(arr).all():
        raise FloatingPointError("nonfinite approach evaluation")
    out = []
    for i, values in enumerate(arr.tolist()):
        block, j = divmod(i, len(e.info))
        name, depth = blocks[block // 2]
        m = dict(zip(metrics, values))
        m["failure"] = REASONS[int(m["failure"])]
        if not m["valid_frames"]:
            m["position_rmse"] = ""
        if not m["acquired_s"]:
            m["acquired_s"] = ""
            m["bad_after_acquired_s"] = ""
        info = e.info[j].copy()
        if depth is not None:
            info["depth"] = depth
        out.append(
            dict(
                model=name, seed=seed, start=("rest", "matched")[block % 2], **info, **m
            )
        )
    return out
