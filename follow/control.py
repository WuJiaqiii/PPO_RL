"""F7-start and optional bounded corrections from PPO."""

import math
import torch


def limit(x, r):
    return x * (r / x.norm(dim=1, keepdim=True).clamp_min(1e-7)).clamp_max(1.0)


def force(o):
    # Reconstruct the thrust direction from the three measured attitude proxies.
    r, p, y = o[:, 6:9].unbind(1)
    c = (1 - p.square()).clamp_min(1e-6).sqrt()
    sr, sy = (r / c).clamp(-1, 1), (y / c).clamp(-1, 1)
    cr, cy = (1 - sr.square()).sqrt(), (1 - sy.square()).sqrt()
    axis = torch.stack([cy * p * cr + sy * sr, sy * p * cr - cy * sr, c * cr], 1)
    return -axis * (9.81 + 3 * o[:, 12:13])


class Flight:
    def __init__(self, c, e):
        self.e = e
        self.cfg = c["control"]
        self.bound = e.u.pos.new_tensor(self.cfg["residual_bound"])
        self.speed_plan = c.get("speed_plan")
        if self.speed_plan:
            # LongCampaign stores consecutive lanes per (controller, profile, depth).
            plans = [self.speed_plan[name] for name, _, _ in e.blocks]
            self.speed_params = e.u.pos.new_tensor(plans).repeat_interleave(
                e.n // len(plans), dim=0
            )
        self.cap = 5 * math.sin(math.radians(self.cfg["tilt_ref_deg"]))
        self.normal = 5 * math.sin(math.radians(self.cfg["loaded_ref_deg"]))
        self.loaded = 5 * math.sin(math.radians(self.cfg["loaded_deg"]))
        self.delta = e.u.pos.new_zeros(e.n, 4)
        self.current = e.observe()
        self.raw = e.raw
        self.prev = self.current[:, 3:6]
        self.f = force(self.current)
        self.load = torch.zeros_like(self.prev)
        self.acc = torch.zeros_like(self.prev)
        self.target = self.prev
        self.target_est = torch.zeros_like(self.prev[:, :2])
        self.limited = self.prev[:, :2]
        self.relative = self.target_est
        self.age = torch.zeros_like(self.prev[:, :1])
        self.rel_v = torch.zeros_like(self.prev)
        self.rel_a = torch.zeros_like(self.prev)

    def update(self, o, raw, dt):
        v = o[:, 3:6]
        f = force(o)
        p = self.cfg
        diff = ((raw - self.raw) / dt).clamp(-p["difference_cap"], p["difference_cap"])
        self.raw, self.current = raw, o
        self.target_est = self.target_est.lerp(
            v[:, :2] - diff[:, :2], dt / (dt + p["filter_tau"])
        )
        d = self.target_est - self.limited
        ratio = (dt * p["estimate_slew_mps2"] / d.norm(dim=1, keepdim=True).clamp_min(1e-8)).clamp_max(1.0)
        self.limited = self.limited + ratio * d
        self.relative = v[:, :2] - self.limited
        # Average applied force minus observed acceleration estimates opposing load.
        df = (self.f + f) * 0.5 - (v - self.prev) / dt
        df[:, 2] += 9.81
        self.load = self.load.lerp(
            limit(df, 7.0), dt / (dt + self.cfg["disturbance_tau"])
        )
        # Differentiate the measured relative displacement, using midpoint ego velocity.
        target = (self.prev + v) * 0.5 - diff
        # Optional two-pole low-pass on estimated target velocity before
        # differentiation. Initialize both poles on the first valid sample.
        tau = self.cfg.get("velocity_tau", 0.)
        if tau:
            gain = dt / (dt + tau)
            prior = getattr(self, "velocity_stage", self.target)
            self.velocity_stage = torch.where(self.age > 0, prior.lerp(target, gain), target)
            target = torch.where(self.age > 0, self.target.lerp(self.velocity_stage, gain), target)
        alpha = dt / (dt + self.cfg["accel_tau"])
        a = self.acc.lerp((target - self.target) / dt, alpha)
        self.acc = torch.where(self.age > 0, a, 0.0)
        self.target = target
        self.prev, self.f = v, f
        self.age = self.age + 1

    def reset(self, mask):
        self.e.reset(mask)
        o = self.current = self.e.observe()
        self.raw = self.e.raw
        self.rel_v.masked_fill_(mask[:, None], 0)
        self.rel_a.masked_fill_(mask[:, None], 0)
        for key, val in (
            ("target_est", 0.0),
            ("limited", o[:, 3:5]),
            ("relative", 0.0),
            ("prev", o[:, 3:6]),
            ("f", force(o)),
            ("load", 0.0),
            ("acc", 0.0),
            ("age", 0.0),
            ("target", o[:, 3:6]),
        ):
            setattr(self, key, torch.where(mask[:, None], val, getattr(self, key)))

    @staticmethod
    def ramp(x, band):
        lo, hi = band
        return ((x - lo) / (hi - lo)).clamp(0.0, 1.0)

    def speed_budget(self, v):
        if not self.speed_plan:
            return self.cfg["reference_mps"] ** 2
        base, lead, trigger, gain, floor = self.speed_params.split(1, dim=1)
        # Estimated NED acceleration from measured thrust and filtered load.
        # Ignore deceleration to avoid releasing the correction prematurely.
        acceleration = self.f - self.load
        acceleration[:, 2] += 9.81
        speed = v.norm(dim=1, keepdim=True)
        along = (v * acceleration).sum(1, keepdim=True) / speed.clamp_min(0.5)
        forecast = speed + lead * along.clamp(0, 6)
        reduction = gain * (forecast - trigger).clamp_min(0)
        return torch.maximum(base - reduction, floor).square()

    def command(self):
        o = self.current
        v = o[:, 3:6]
        # F7 horizontal PD is equivalent to tracking v_ref = v_target - Kp/Kd * error.
        # Leave headroom for vertical motion and for the acceleration feed-forward.
        ref = self.target[:, :2] - (0.48 / 1.1) * o[:, :2]
        vz = torch.maximum(v[:, 2:].abs(), self.target[:, 2:].abs())
        budget = (self.speed_budget(v) - vz.square()).clamp_min(0).sqrt()
        scale = (budget / ref.norm(dim=1, keepdim=True).clamp_min(1e-6)).clamp_max(1.0)
        correction = ref * (1.0 - scale) * (1.1 / 0.48)
        xy = o[:, :2] + correction
        # Use only measured opposing load along velocity. No access to the drag parameter.
        vel = v[:, :2]
        speed = vel.norm(dim=1, keepdim=True)
        d = (self.load[:, :2] * vel).sum(1, keepdim=True) / speed.clamp_min(2.0).pow(3)
        lag = (-self.raw[:, :1]).clamp_min(0)
        boost = self.ramp(lag, self.cfg["fade_m"]) * self.ramp(d, self.cfg["drag_band"])
        loaded = self.normal + boost * (
            self.loaded - self.normal
        )
        accel = limit(self.acc, self.cfg["accel_limit"])
        ff = self.load + accel
        relative = torch.where(self.age > 0, v[:, :2] - self.target[:, :2], self.relative)
        u = -0.48 * xy - 1.1 * relative
        u = (
            u
            + 5 * ff[:, :2] / (9.81**2 + ff[:, :2].square().sum(1, keepdim=True)).sqrt()
        )
        # Admit more bank only under high observed load, after take-up.
        fraction = ((self.load[:, :2].norm(dim=1, keepdim=True) - 3.0) / 1.5).clamp(0.0, 1.0)
        cap = self.cap + fraction * (loaded - self.cap)
        u = limit(u, cap)
        # Track vertical motion and compensate lift loss in turns.
        correction = (-force(o)[:, 2:3] / (9.81 + 3 * o[:, 12:13])).clamp(0.8, 1.0)
        lift = (9.81 - ff[:, 2:]) / correction
        vz = torch.where(self.age > 0, self.target[:, 2:], 0.0)
        vertical = (
            1.3 * o[:, 2:3]
            + 1.1 * (v[:, 2:] - vz)
            + ((lift - 9.81) / 3).clamp(-0.95, 0.95).atanh()
        )
        return torch.cat(
            [
                vertical,
                u[:, 1:] - 5 * o[:, 6:7] - 0.35 * o[:, 9:10],
                -u[:, :1] - 5 * o[:, 7:8] - 0.35 * o[:, 10:11],
                -2 * o[:, 8:9] - 0.2 * o[:, 11:12],
            ],
            1,
        )

    def actor(self):
        self.cmd = self.command()
        signed_log = self.raw.sign() * self.raw.abs().log1p()
        return torch.cat([
            signed_log, self.current[:, 3:], self.relative,
            self.load, self.acc.clamp(-3, 3), self.cmd.tanh(),
        ], 1)

    def value_input(self):
        # The critic alone sees simulator state and camera noise channels.
        e = self.e
        tau = torch.stack((e.u.tau_rate, e.u.tau_thrust), 1) * 10
        return torch.cat([
            e.ref - e.u.pos, self.rel_v, self.rel_a, self.current[:, 3:],
            tau, e.wind[:, None], e.u.drag[:, None],
            self.current.new_zeros(e.n, 2), e.noise_px,
        ], 1)

    def transition(self, residual):
        action = (self.cmd + self.bound * residual).tanh()
        o, reward, bad, timeout = self.e.transition(action)
        vel = self.e.relative_velocity
        self.rel_a = torch.where(self.age > 0, (vel - self.rel_v) / self.e.dt, 0.0)
        self.rel_v = vel
        self.update(o, self.e.raw, self.e.dt)
        reward = (
            reward - 0.12 * vel.square().sum(1).clamp_max(16)
            - 0.02 * residual.square().sum(1)
        )
        return reward, bad, timeout

    def step(self):
        self.cmd = self.command()
        return self.transition(self.delta)[1]
