"""Batch07: paired stationary courses and low-speed synthetic filming."""

import torch
from scripts.run_position_hold import Hold
from scripts.b05_distribution import Distribution

HOLD = (0, 1, 3, 9)
FOLLOW = (0, 1, 2, 3)


def curriculum(tasks, arm, stage):
    # Sampling slots. Rehearsal assigns 75% to current, 25% to previous.
    if arm == "mixed":
        return tasks
    if arm == "reverse":
        tasks = tasks[::-1]
    if arm == "replay" and stage:
        return tasks[:stage] + (tasks[stage],) * (3 * stage)
    if arm not in ("serial", "reverse", "replay"):
        raise ValueError(arm)
    return tasks[stage : stage + 1]


def select(q, slots):
    table = q.new_tensor(slots)
    return table[((q + 1) * (0.5 * len(slots))).long().clamp(0, len(slots) - 1)]


class HoldCourses(Distribution):
    def __init__(self, n, d, key, h, slots):
        self.slots = tuple({0: 0, 1: 3, 3: 5, 9: 8}[i] for i in slots)
        super().__init__(n, d, key, h, "B03", 0.0)

    def draw_case(self, q):
        return select(q, self.slots)


def box_features(box):
    """Normalized cx,cy,w,h. Level, stabilized +X camera, fx/W=fy/H=.5."""
    x, y, w, h = box.unbind(-1)
    depth = 0.15 / ((w + h) * 0.5).clamp_min(1e-5)
    return torch.stack((2.0 - depth, (0.5 - x) * 2 * depth, (0.5 - y) * 2 * depth), -1)


def filming_observation(box, own, visible):
    # own contains velocity, attitude proxy, rates and thrust only.
    error = torch.where(
        visible[:, None], box_features(box), torch.zeros_like(own[:, :3])
    )
    return torch.cat((error, own), 1)


class Filming(Hold):
    """Goal: film a virtual 30 cm square at a fixed 2 m offset, never contact."""

    def __init__(self, n, d, key, h, slots, disturbed=False):
        self.slots = slots
        self.copies = 1
        self.disturbed = disturbed
        self.rng = torch.Generator(device=d).manual_seed(key + 45000)
        self.motion = torch.zeros(n, device=d)
        self.phase = torch.zeros(n, device=d)
        self.wind = torch.zeros(n, device=d)
        super().__init__(n, d, key, 2, h)
        self.origin = self.ref.clone()
        self.ref = self.origin.repeat(n, 1)
        self.reset(torch.ones_like(self.failed))

    def reset(self, mask):
        if not hasattr(self, "origin"):
            return super().reset(mask)
        self.ref = torch.where(mask[:, None], self.origin, self.ref)
        super().reset(mask)
        q = torch.rand(self.n, 2, generator=self.rng, device=self.device)
        self.phase = torch.where(mask, q[:, 0] * 6.283185, self.phase)
        self.motion = torch.where(
            mask, select(2 * q[:, 1] - 1, self.slots), self.motion
        )
        self.wind.masked_fill_(mask, 0.0)
        self.measure()

    def route(self, t):
        # All routes start at zero displacement for every sampled phase.
        a = self.phase
        k = self.motion
        u = 0.55 * t + a
        s = u.sin() - a.sin()
        c = u.cos() - a.cos()
        x = torch.where(
            k == 1,
            0.22 * t,
            torch.where(
                k == 2,
                0.14 * t,
                torch.where(k == 3, 0.52 * s, torch.where(k == 4, 0.48 * s, 0.0)),
            ),
        )
        y = torch.where(
            k == 2,
            0.38 * s,
            torch.where(
                k == 3,
                0.52 * c,
                torch.where(k == 4, 0.27 * ((2 * u).sin() - (2 * a).sin()), 0.0),
            ),
        )
        z = torch.where(k == 4, 0.10 * c, 0.0)
        return self.origin + torch.stack((x, y, z), 1)

    def measure(self):
        # Only the synthetic sensor and scorer see world geometry.
        rel = self.ref - self.u.pos
        d = rel[:, 0] + 2.0
        z = d.clamp_min(0.01)
        self.box = torch.stack(
            (0.5 + 0.5 * rel[:, 1] / z, 0.5 + 0.5 * rel[:, 2] / z, 0.15 / z, 0.15 / z),
            1,
        )
        self.visible = (d > 0) & (
            (self.box[:, :2] - 0.5).abs() + self.box[:, 2:] / 2 <= 0.5
        ).all(1)
        self.range = torch.sqrt(d.square() + rel[:, 1:].square().sum(1))
        self.err = rel.norm(dim=1)

    def observe(self):
        self.measure()
        own = super().observe()[:, 3:]
        return filming_observation(self.box, own, self.visible)

    def transition(self, a):
        old = self.ref
        self.ref = self.route((self.age + 1) * self.dt)
        if self.disturbed:
            noise = torch.rand(
                self.n // self.copies, device=self.device, generator=self.rng
            ).repeat(self.copies)
            self.wind = 0.94 * self.wind + 0.1 * (2 * noise - 1)
            self.u.vel[:, 1] += self.dt * self.wind.clamp(-0.4, 0.4)
        # Use native plant and true safety checks. Actor observes only after measure.
        obs, _, bad, end = super().transition(a)
        bad = bad | (self.err > 2.0) | ~self.visible | (self.range < 1.0)
        dv = self.u.vel - (self.ref - old) / self.dt
        reward = (
            1
            - 3 * self.err.square()
            - 0.6 * dv.square().sum(1)
            - 3 * obs[:, 6:9].square().sum(1)
            - 0.02 * a.square().sum(1)
            - 15 * bad
        )
        return obs, reward, bad, end
