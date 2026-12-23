"""Causal controller. Its only inputs are measurements and controller settings."""

import math
import torch
from torch import nn
from ..batch16 import agent as b16
from ..batch17 import agent as b17

ARMS = ("A7", "M1", "M2", "M3", "M4", "M5", "M6", "M7")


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


class Controller:
    def __init__(self, c, levels):
        self.cfg = c["motion"]
        self.nominal = c["control"]["nominal_drag"]
        self.level = levels[:, None]
        self.bound = levels.new_tensor(self.cfg["residual_bound"], dtype=torch.float32)
        self.cap = 5 * math.sin(math.radians(self.cfg["tilt_ref_deg"]))
        self.loaded = 5 * math.sin(math.radians(self.cfg["loaded_ref_deg"]))
        self.prev = None

    def update(self, s, dt):
        o = s.current
        v = o[:, 3:6]
        f = force(o)
        if self.prev is None:
            self.prev = v
            self.f = f
            self.load = torch.zeros_like(v)
            self.acc = torch.zeros_like(v)
            self.target = v
            self.age = torch.zeros_like(v[:, :1])
            return
        # Average applied force minus observed acceleration estimates opposing load.
        df = (self.f + f) * 0.5 - (v - self.prev) / dt
        df[:, 2] += 9.81
        self.load = self.load.lerp(
            limit(df, 7.0), dt / (dt + self.cfg["disturbance_tau"])
        )
        # Differentiate the measured relative displacement, using midpoint ego velocity.
        target = (self.prev + v) * 0.5 - s.diff
        alpha = dt / (dt + self.cfg["accel_tau"])
        a = self.acc.lerp((target - self.target) / dt, alpha)
        self.acc = torch.where(self.age > 0, a, 0.0)
        self.target = target
        self.prev, self.f = v, f
        self.age = self.age + 1

    def reset(self, mask, o):
        for key, val in (
            ("prev", o[:, 3:6]),
            ("f", force(o)),
            ("load", 0.0),
            ("acc", 0.0),
            ("age", 0.0),
            ("target", o[:, 3:6]),
        ):
            setattr(self, key, torch.where(mask[:, None], val, getattr(self, key)))

    def command(self, s):
        o = s.current
        k = self.level
        v = o[:, 3:6]
        drag = self.nominal * v * v.norm(dim=1, keepdim=True)
        load = torch.where(k >= 3, self.load, torch.where(k == 2, drag, 0.0))
        accel = limit(self.acc, self.cfg["accel_limit"])
        ff = load + torch.where(k >= 4, accel, 0.0)
        relative = torch.where(
            (k >= 6) & (self.age > 0), v[:, :2] - self.target[:, :2], s.relative
        )
        u = -0.48 * o[:, :2] - 1.1 * relative
        u = (
            u
            + 5 * ff[:, :2] / (9.81**2 + ff[:, :2].square().sum(1, keepdim=True)).sqrt()
        )
        # M7 admits more bank only under high observed load, after take-up.
        fraction = ((load[:, :2].norm(dim=1, keepdim=True) - 3.0) / 1.5).clamp(0.0, 1.0)
        cap = self.cap + (k >= 7) * fraction * (self.loaded - self.cap)
        u = torch.where(k >= 1, limit(u, cap), u)
        thrust = 1.3 * o[:, 2:3] + 1.1 * v[:, 2:]
        # M5 also tracks vertical motion and compensates lift loss in turns.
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
                torch.where(k >= 5, vertical, thrust),
                u[:, 1:] - 5 * o[:, 6:7] - 0.35 * o[:, 9:10],
                -u[:, :1] - 5 * o[:, 7:8] - 0.35 * o[:, 10:11],
                -2 * o[:, 8:9] - 0.2 * o[:, 11:12],
            ],
            1,
        )

    def features(self, s, cmd):
        return torch.cat(
            [s.current, s.relative, self.load, self.acc.clamp(-3, 3), cmd.tanh()], 1
        )


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = b16.net(25, c["width"], 4)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.logstd = nn.Parameter(torch.full((4,), -1.3))

    def forward(self, x):
        return self.net(x)

    def dist(self, x):
        return torch.distributions.Normal(
            self(x), self.logstd.clamp(-5, 0).exp(), validate_args=False
        )


class Stream(b17.Stream):
    def __init__(self, e, c, levels):
        super().__init__(e, b17.ARMS["A7"], c)
        self.ctrl = Controller(c, levels)
        self.ctrl.update(self.signals, e.dt)

    def actor(self):
        self.cmd = self.ctrl.command(self.signals)
        return self.ctrl.features(self.signals, self.cmd)

    def transition(self, residual):
        self.action = (self.cmd + self.ctrl.bound * residual).tanh()
        r, b, t = super().transition(self.action)
        self.ctrl.update(self.signals, self.e.dt)
        return (
            r
            - 0.12 * self.rel_v.square().sum(1).clamp_max(16)
            - 0.02 * residual.square().sum(1),
            b,
            t,
        )

    def reset(self, done):
        super().reset(done)
        self.ctrl.reset(done, self.signals.current)
