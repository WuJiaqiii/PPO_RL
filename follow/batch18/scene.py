"""Paired draws, exact boxes. Route labels and coefficients stay in the simulator."""

import torch
from ..b15_env import Trials

CUSTOM = ("slalom", "wave", "combo")


def cases(c, suites):
    return [
        dict(
            suite=k, route=r, speed=float(v), drag=float(d), depth=float(z), start=start
        )
        for k in suites
        for r, v, d, z in c["motion"]["suites"][k]
        for start in ("rest", "matched")
    ]


class Motion(Trials):
    def __init__(self, c, base, rows, n, seed, device, h):
        specs = [
            dict(
                r, route="line" if r["route"] in CUSTOM else r["route"], profile="clean"
            )
            for r in rows
        ]
        super().__init__(c, base, specs, n, seed, device, h)

        def field(fn):
            return torch.tensor([fn(r) for r in rows], device=device)[self.ids]

        self.custom = field(
            lambda r: (CUSTOM.index(r["route"]) + 1) if r["route"] in CUSTOM else 0
        )
        self.matched = field(lambda r: r["start"] == "matched")
        self.u.drag = field(lambda r: float(r["drag"]))
        self.cruise = self.speed[:, None].repeat(1, 2)
        self.depth = self.initial_depth[:, None].repeat(1, 2)
        self.initialize(torch.ones_like(self.matched))

    def initialize(self, mask):
        v = (self.route(torch.full_like(self.speed, self.dt)) - self.ref) / self.dt
        self.u.vel = torch.where(
            mask[:, None], torch.where(self.matched[:, None], v, 0.0), self.u.vel
        )

    def reset(self, mask):
        super().reset(mask)
        if hasattr(self, "matched"):
            self.initialize(mask)

    def route(self, t):
        old = super().route(t)
        p = self.phase
        # Continuous surge between 50% and 100% nominal forward speed.
        w = 0.85
        surge = self.speed * (0.75 * t + 0.25 * ((p + w * t).sin() - p.sin()) / w)
        x = torch.where(self.custom >= 2, surge, self.speed * t)
        a = p + 0.9 * t
        y = 3 * (a.sin() - p.sin())
        z = 1.6 * ((p + 0.65 * t).cos() - p.cos())
        y = torch.where(self.custom == 2, 0.0, y)
        z = torch.where(self.custom == 2, 0.0, z)
        return torch.where(
            (self.custom > 0)[:, None], self.start + torch.stack((x, y, z), 1), old
        )
