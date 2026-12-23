"""Paired Batch19 trajectories with two explicitly separated sensor/error envelopes."""

import copy
import torch
from batch20.approach import Approach
from follow.batch19.motion import Campaign


def conditions(p):
    return [(profile, d) for profile in ("native", "ideal") for d in p[profile]]


class LongCampaign(Campaign):
    def __init__(self, c, base, blocks, seed, device, mode="test"):
        p = c["long_range"]
        fit = p["fit"]
        self.training = mode == "train"
        seconds = (
            fit["chunk_s"] * fit["chunks"]
            if self.training
            else p["acquire_s"]
            + (p["windows_s"][0] if mode == "validation" else p["windows_s"][-1])
        )
        samples = {
            "train": fit["samples"],
            "validation": fit["validation_samples"],
            "test": p["samples"],
        }[mode]
        local = dict(c, campaign=dict(c["campaign"], samples=samples, seconds=seconds))
        families = c["campaign"]["families"] + (
            c["campaign"]["unseen"] if mode == "test" else []
        )
        world = copy.deepcopy(base["world"])
        camera = world["camera"]
        original = camera["min_px"]
        camera["min_px"] = p["ideal_min_px"]
        super().__init__(local, dict(base, world=world), families, seed, device, blocks)
        self.shift_step = p["shift_s"] * 50
        self.blocks = blocks

        def col(fn):
            return torch.tensor(
                [float(fn(k, d)) for _, k, d in blocks], device=device
            ).repeat_interleave(self.n // len(blocks))

        self.min_pixels = col(
            lambda k, d: original if k == "native" else p["ideal_min_px"]
        )
        self.error_limit = col(
            lambda k, d: world["max_error"] if k == "native" else p["ideal_max_error"]
        )
        self.max_error_sq = self.error_limit.square()
        depth = col(lambda k, d: d)
        shift = self.u.pos - self.ref
        shift[:, 0] = self.gap - depth
        shift[:, 1:] *= (depth / self.initial_depth)[:, None]
        self.initial_depth = depth
        # Same launch region across all depths. Keep a full forward corridor and
        # room above/below for the scaled initial image offset.
        self.start = self.start.clone()
        self.start[:, 0] = -1220.0
        self.start[:, 1] *= 0.35
        self.start[:, 2] = self.start[:, 2].clamp(-145.0, -90.0)
        self.ref = self.start.clone()
        self.u.pos = self.ref + shift
        first = (self.start + self.paths[1].repeat(self.copies, 1) - self.ref) / self.dt
        self.u.vel = torch.where(self.matched[:, None], first, 0.0)
        self.measure()
        if (
            not bool(self.visible.all())
            or bool((self.err > self.error_limit).any())
            or bool((self.u.pos[:, :2].abs() > self.limits[:2] / 2).any())
            or bool(
                ((self.u.pos[:, 2] > 0) | (self.u.pos[:, 2] < -self.limits[2])).any()
            )
        ):
            raise ValueError("invalid initial flight geometry")
        if self.training:
            self.path_index = self.index % len(self.info)
            self.initial = {
                k: getattr(self.u, k).clone()
                for k in ("pos", "vel", "rate", "rot", "thrust")
            }

    def measure(self):
        super().measure()
        if hasattr(self, "min_pixels"):
            self.visible &= self.box[:, 2] * self.res[0] >= self.min_pixels

    def route(self, t):
        if hasattr(self, "path_index"):
            return self.start + self.paths[self.age + 1, self.path_index]
        return super().route(t)

    def transition(self, command):
        # The original half-way assignment repeats the same value after this step.
        if self.tick == self.shift_step:
            self.u.drag = self.after
        return super().transition(command)

    def reset(self, mask):
        if not hasattr(self, "initial"):
            return super().reset(mask)
        # Only training slots reset. Preserve the clock and history of other lanes.
        for k, v in self.initial.items():
            old = getattr(self.u, k)
            setattr(
                self.u,
                k,
                torch.where(mask.reshape((-1,) + (1,) * (v.ndim - 1)), v, old),
            )
        self.ref = torch.where(mask[:, None], self.start, self.ref)
        self.age.masked_fill_(mask, 0)
        self.wind.masked_fill_(mask, 0.0)
        self.buffer.masked_fill_(mask[None, :, None], 0.0)
        self.measure()


class Flight(Approach):
    """Same F7-start backbone for fixed control, collection and deterministic evaluation."""

    def __init__(self, c, e):
        super().__init__(c, e, [("F7-start", depth) for _, _, depth in e.blocks])

    def actor(self):
        self.s.cmd = self.command()
        x = self.s.ctrl.features(self.s.signals, self.s.cmd)
        # Only the residual MLP needs the long-range magnitude. Keep F7 unmodified.
        err = self.s.signals.raw
        return torch.cat([err.sign() * err.abs().log1p(), x[:, 3:]], 1)

    def value_input(self):
        return self.s.value_input()

    def transition(self, a):
        return self.s.transition(a)

    def reset(self, mask):
        self.s.reset(mask)
