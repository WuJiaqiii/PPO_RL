"""Frozen paired experiments. Scoring uses only real simulated flight after each command."""

import torch
from ..batch18.control import Stream, Residual
from ..batch17.eval import REASONS, failures
from .motion import Campaign

LEVEL = {"M5": 5, "M6": 6, "M7": 7, "F7": 7, "D7": 7, "FD7": 7, "M6_PPO": 6}


class Policy:
    def __init__(self, c, e, names, checkpoint=None):
        block = e.n // len(names)
        p = c["campaign"]

        def col(fn):
            return torch.tensor(
                [fn(x) for x in names], device=e.device
            ).repeat_interleave(block)

        self.s = Stream(e, c, col(LEVEL.get))
        ctrl = self.s.ctrl
        tau = col(
            lambda x: p["fast_tau"] if x in ("F7", "FD7") else c["motion"]["accel_tau"]
        )
        ctrl.cfg = dict(ctrl.cfg, accel_tau=tau[:, None])
        self.damp = col(lambda x: p["extra_damping"] if x in ("D7", "FD7") else 0.0)[
            :, None
        ]
        self.delta = torch.zeros(e.n, 4, device=e.device)
        self.m = None
        if "M6_PPO" in names:
            ck = torch.load(checkpoint, map_location=e.device, weights_only=True)
            if ck["arm"] != "M6" or ck["step"] <= 0:
                raise ValueError("use a trained Batch18 M6 residual, not step 0")
            self.m = Residual(c).to(e.device)
            self.m.load_state_dict(ck["model"])
            self.m.eval()
            i = names.index("M6_PPO") * block
            self.section = slice(i, i + block)

    def step(self):
        x = self.s.actor()
        self.s.cmd[:, 1:3] -= self.damp * self.s.signals.current[:, 9:11]
        if self.m is not None:
            self.delta[self.section] = self.m(x[self.section]).tanh()
        return self.s.transition(self.delta)[1]


@torch.no_grad()
def simulate(c, base, split, seed, device, checkpoint=None):
    p = c["campaign"]
    names = p["candidates"]
    families = p["families"] + (p["unseen"] if split == "heldout" else [])
    e = Campaign(c, base, families, seed, device, names)
    policy = Policy(c, e, names, checkpoint)
    live = torch.ones_like(e.visible)
    reason = torch.zeros_like(e.age)
    when = torch.full_like(e.age, e.horizon)
    run = torch.zeros_like(e.age)
    longest = run.clone()
    peak = torch.zeros(e.n, 2, device=device)
    sums = torch.zeros(e.n, 6, device=device)
    warm = p["warmup_s"] * 50
    h = e.horizon - warm
    previous = torch.zeros_like(policy.delta)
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
                        e.u.rot[:, 2, 2].clamp(-1, 1).acos().rad2deg(),
                        e.u.vel.norm(dim=1),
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
            run = torch.where(good, 0, run + 1)
            longest = torch.maximum(longest, run)
            sums[:, 0] += good
            sums[:, 1] += live
            sums[:, 2] += torch.where(live, e.err.clamp_max(130), 130.0)
            sums[:, 3] += torch.where(live, e.err.square(), 0.0)
            sums[:, 4] += torch.where(live, policy.s.rel_v.square().sum(1), 0.0)
            sums[:, 5] += torch.where(live, (e.applied - previous).square().sum(1), 0.0)
        previous = e.applied
    count = sums[:, 1].clamp_min(1)
    metrics = dict(
        complete=live,
        success=live & (10 * sums[:, 0] >= 9 * h),
        score=sums[:, 0] / h,
        penalized_mae=sums[:, 2] / h,
        position_rmse=(sums[:, 3] / count).sqrt(),
        velocity_rmse=(sums[:, 4] / count).sqrt(),
        delta_rms=(sums[:, 5] / count).sqrt(),
        max_bad_s=longest * e.dt,
        peak_tilt=peak[:, 0],
        peak_speed=peak[:, 1],
        seconds=when * e.dt,
        failure=reason,
        valid_frames=sums[:, 1],
    )
    arr = torch.stack(list(metrics.values()), 1).cpu()
    if not torch.isfinite(arr).all():
        raise FloatingPointError("nonfinite simulation")
    rows = []
    for i, values in enumerate(arr.tolist()):
        block, j = divmod(i, len(e.info))
        m = dict(zip(metrics, values))
        m["failure"] = REASONS[int(m["failure"])]
        if not m["valid_frames"]:
            for k in ("position_rmse", "velocity_rmse", "delta_rms"):
                m[k] = ""
        rows.append(
            dict(
                model=names[block // 2],
                seed=seed,
                start=("rest", "matched")[block % 2],
                **e.info[j],
                **m
            )
        )
    return rows
