"""F7 approach control in the simulated filming task. Sensor inputs only."""

import math
from types import SimpleNamespace
import torch
from follow.batch19.experiment import Policy

ARMS = ("F7", "F7-speed", "F7-start")


class Approach(Policy):
    def __init__(self, c, e, blocks):
        super().__init__(c, e, ["F7"] * len(blocks))
        self.p = c["approach"]
        self.kind = torch.tensor(
            [ARMS.index(name) for name, _ in blocks], device=e.device
        ).repeat_interleave(e.n // len(blocks))[:, None]
        self.normal = self.s.ctrl.loaded
        self.loaded = 5 * math.sin(math.radians(self.p["loaded_deg"]))

    @staticmethod
    def ramp(x, band):
        lo, hi = band
        return ((x - lo) / (hi - lo)).clamp(0.0, 1.0)

    def command(self):
        s = self.s.signals
        ctrl = self.s.ctrl
        o = s.current
        v = o[:, 3:6]
        # F7 horizontal PD is equivalent to tracking v_ref = v_target - Kp/Kd * error.
        # Leave headroom for vertical motion and for the acceleration feed-forward.
        ref = ctrl.target[:, :2] - (0.48 / 1.1) * o[:, :2]
        vz = torch.maximum(v[:, 2:].abs(), ctrl.target[:, 2:].abs())
        budget = (self.p["reference_mps"] ** 2 - vz.square()).clamp_min(0).sqrt()
        scale = (budget / ref.norm(dim=1, keepdim=True).clamp_min(1e-6)).clamp_max(1.0)
        correction = ref * (1.0 - scale) * (1.1 / 0.48)
        xy = o[:, :2] + torch.where(self.kind > 0, correction, 0.0)
        # Use only measured opposing load along velocity. No access to the drag parameter.
        vel = v[:, :2]
        speed = vel.norm(dim=1, keepdim=True)
        d = (ctrl.load[:, :2] * vel).sum(1, keepdim=True) / speed.clamp_min(2.0).pow(3)
        lag = (-s.raw[:, :1]).clamp_min(0)
        boost = self.ramp(lag, self.p["fade_m"]) * self.ramp(d, self.p["drag_band"])
        ctrl.loaded = self.normal + (self.kind == 2) * boost * (
            self.loaded - self.normal
        )
        return ctrl.command(
            SimpleNamespace(current=torch.cat([xy, o[:, 2:]], 1), relative=s.relative)
        )

    def step(self):
        self.s.cmd = self.command()
        return self.s.transition(self.delta)[1]
