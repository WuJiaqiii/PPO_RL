"""One continuous flight, independent acquisition and fixed-duration follow clocks."""

import torch
from .control import Flight
from .scene import LongCampaign, conditions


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


def failures(e, bad, strict=False):
    conditions = [
        (~e.visible) & (not getattr(e, "shadow", False)),
        e.range < e.near_limit,
        e.outside,
        e.err > e.error_limit,
        e.over if strict else e.speed_bad,
        e.u.rot[:, 2, 2] < e.max_tilt_cos,
        e.u.rot[:, 0, 0] < e.min_heading_cos,
    ]
    code = torch.full_like(e.age, len(REASONS) - 1)
    for i, x in reversed(list(enumerate(conditions, 1))):
        code = torch.where(x, i, code)
    return torch.where(bad, code, 0)


class Clock:
    def __init__(self, p, age, validation=False):
        self.deadline = p["acquire_s"] * 50
        self.confirm = p["confirm_s"] * 50
        self.fixed = p["fixed_s"] * 50
        self.warm = p["warmup_s"] * 50
        self.windows = [v * 50 for v in p["windows_s"]]
        if validation:
            self.windows = self.windows[:1]
        self.tick = 0
        self.enter = torch.zeros_like(age)
        self.streak = torch.zeros_like(age)
        self.first_bad = torch.full_like(age, self.deadline + self.windows[-1] + 1)
        self.reason = torch.zeros_like(age)
        self.fixed_good = torch.zeros_like(age)
        self.counts = {
            w: torch.zeros(len(age), 6, device=age.device) for w in self.windows
        }
        self.run = torch.zeros_like(age)
        self.peak_speed = torch.zeros_like(age, dtype=torch.float32)
        self.peak_tilt = torch.zeros_like(self.peak_speed)

    def update(self, good, err, bad, reason, speed, tilt):
        self.tick += 1
        t = self.tick
        was_live = self.first_bad > t
        first = was_live & bad
        self.first_bad = torch.where(first, t, self.first_bad)
        self.reason = torch.where(first, reason, self.reason)
        live = self.first_bad > t
        good = live & good
        if self.warm < t <= self.fixed:
            self.fixed_good += good
        if t <= self.deadline:
            self.streak = torch.where(good, self.streak + 1, 0)
            self.enter = torch.where(
                (self.enter == 0) & (self.streak >= self.confirm), t, self.enter
            )
        elapsed = t - self.enter
        active = was_live & torch.where(
            self.enter > 0, elapsed <= self.windows[-1], t <= self.deadline
        )
        self.peak_speed = torch.where(
            active, torch.maximum(self.peak_speed, speed), self.peak_speed
        )
        self.peak_tilt = torch.where(
            active, torch.maximum(self.peak_tilt, tilt), self.peak_tilt
        )
        # Exclude all confirmation frames. Never retry or restart the scoring window.
        tracking = (self.enter > 0) & (elapsed > 0)
        self.run = torch.where(tracking & ~good, self.run + 1, 0)
        for w, buf in self.counts.items():
            inside = tracking & (elapsed <= w)
            valid = inside & live
            buf[:, 0] += inside & good
            buf[:, 1] += valid
            buf[:, 2] += torch.where(valid, err.square(), 0.0)
            buf[:, 3] = torch.maximum(buf[:, 3], torch.where(inside, self.run, 0))
            buf[:, 4] += inside & good & (self.run == 0) & (buf[:, 5] > 0)
            buf[:, 5] = torch.where(inside, self.run, buf[:, 5])

    def metrics(self):
        has = self.enter > 0
        end = torch.where(has, self.enter + self.windows[-1], self.deadline)
        failed = self.first_bad <= end
        result = dict(
            acquired=has,
            acquired_s=self.enter * 0.02,
            fixed_success=(self.first_bad > self.fixed)
            & (10 * self.fixed_good >= 9 * (self.fixed - self.warm)),
            fixed_score=self.fixed_good / (self.fixed - self.warm),
            peak_speed=self.peak_speed,
            peak_tilt=self.peak_tilt,
            seconds=torch.minimum(self.first_bad, end) * 0.02,
            failure=torch.where(failed, self.reason, torch.where(has, 0, len(REASONS))),
        )
        for w, buf in self.counts.items():
            complete = has & (self.first_bad > self.enter + w)
            suffix = str(w // 50)
            for name, value in dict(
                complete=complete,
                success=complete & (10 * buf[:, 0] >= 9 * w),
                score=buf[:, 0] / w,
                valid_frames=buf[:, 1],
                rmse=(buf[:, 2] / buf[:, 1].clamp_min(1)).sqrt(),
                longest_bad_s=buf[:, 3] * 0.02,
                recoveries=buf[:, 4],
            ).items():
                result[name + "_" + suffix] = value
        return result


@torch.no_grad()
def evaluate(c, models, seed, device, validation=False):
    p = c["long_range"]
    cases = (
        conditions(p)
        if not validation
        else [("ideal", d) for d in p["fit"]["validation_depths"]]
    )
    blocks = [(name, k, d) for name in models for k, d in cases]
    e = LongCampaign(
        c, blocks, seed, device, "validation" if validation else "test"
    )
    flight = Flight(c, e)
    clock = Clock(p, e.age, validation)
    if e.soft_speed:
        strict = Clock(p, e.age, validation)
        total = torch.zeros_like(e.age)
        longest = torch.zeros_like(e.age)
        hard = torch.zeros_like(e.age)
    quality = c.get("quality", False)
    if quality:
        rate_sq = torch.zeros_like(e.err)
        delta_sq = torch.zeros_like(e.err)
        previous = torch.zeros_like(flight.delta)
    per = e.n // len(models)
    nets = [
        (slice(i * per, (i + 1) * per), net)
        for i, net in enumerate(models.values())
        if net is not None
    ]
    for i in range(e.horizon):
        if nets:
            x = flight.actor()
            for sl, m in nets:
                flight.delta[sl] = m(x[sl]).tanh()
            bad = flight.transition(flight.delta)[1]
        else:
            bad = flight.step()
        good = (e.err < c["tolerance"]) & ((e.box[:, :2] - 0.5).norm(dim=1) < 0.1)
        speed = e.u.vel.norm(dim=1)
        tilt = e.u.rot[:, 2, 2].clamp(-1, 1).acos().rad2deg()
        if e.soft_speed:
            strict_bad = bad | e.over
            strict.update(good, e.err, strict_bad, failures(e, strict_bad, True), speed, tilt)
            t = clock.tick + 1
            active = (clock.first_bad > t) & torch.where(
                clock.enter > 0, t <= clock.enter + clock.windows[-1], t <= clock.deadline)
            total += active & e.over
            longest = torch.maximum(longest, torch.where(active, e.over_ticks, 0))
            hard += active & e.hard
        clock.update(good, e.err, bad, failures(e, bad), speed, tilt)
        if quality:
            elapsed = clock.tick - clock.enter
            valid = ((clock.enter > 0) & (elapsed > 0) & (elapsed <= clock.windows[-1])
                     & (clock.first_bad > clock.tick))
            rate_sq += torch.where(valid, e.u.rate.square().sum(1), 0.)
            delta_sq += torch.where(valid, (e.applied - previous).square().sum(1), 0.)
            previous.copy_(e.applied)
        if (i + 1) % (p["progress_s"] * 50) == 0:
            print(
                f"  {seed}  {(i+1)//50}/{e.horizon//50} s   acquired {(clock.enter>0).sum().item()}/{e.n}",
                flush=True,
            )
    metrics = clock.metrics()
    if quality:
        frames = metrics[f"valid_frames_{clock.windows[-1] // 50}"].clamp_min(1)
        metrics.update(body_rate_rms=(rate_sq / frames).sqrt(),
                       command_delta_rms=(delta_sq / frames).sqrt())
    if e.soft_speed:
        metrics.update(over_s=total * e.dt, max_over_s=longest * e.dt, hard_hit=hard)
        for k, v in strict.metrics().items():
            if k in ("failure", "seconds", "peak_speed") or k.startswith("success_"):
                metrics["strict_" + k] = v
    arr = torch.stack(list(metrics.values()), 1).cpu()
    if not torch.isfinite(arr).all():
        raise FloatingPointError("nonfinite evaluation")
    rows = []
    for i, values in enumerate(arr.tolist()):
        block, j = divmod(i, len(e.info))
        name, profile, d = blocks[block // 2]
        m = dict(zip(metrics, values))
        m["failure"] = (*REASONS, "timeout")[int(m["failure"])]
        if e.soft_speed:
            m["strict_failure"] = (*REASONS, "timeout")[int(m["strict_failure"])]
        if not m["acquired"]:
            m["acquired_s"] = ""
        for w in clock.windows:
            k = str(w // 50)
            if not m["valid_frames_" + k]:
                m["rmse_" + k] = ""
            if not m["acquired"]:
                m["longest_bad_s_" + k] = ""
        info = dict(e.info[j], depth=d)
        cam = c["world"]["camera"]
        rows.append(
            dict(
                model=name,
                profile=profile,
                seed=seed,
                start=("rest", "matched")[block % 2],
                initial_px=cam["target_m"] * cam["focal_px"] / d,
                **info,
                **m,
            )
        )
    return rows
