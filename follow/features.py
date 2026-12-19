"""Causal features shared by training, validation and both benchmark runners."""

import torch
from torch import nn
from .ppo import Policy


class History:
    def __init__(self, mode="raw"):
        self.mode = mode
        self.frames = None

    def step(self, o, reset=None):
        if self.mode == "raw":
            return o
        x = o[:, :3]
        if self.frames is None:
            self.frames = x[:, None].expand(-1, 5, -1)
        elif reset is not None:
            self.frames = torch.where(reset[:, None, None], x[:, None], self.frames)
        past = self.frames[:, 0]
        if self.mode == "ema":
            # Causal low-pass on the depth-error channel only.
            z = 0.35 * x[:, :1] + 0.65 * self.frames[:, -1, :1]
            x = torch.cat([z, x[:, 1:]], 1)
            result = torch.cat([z, o[:, 1:]], 1)
        elif self.mode in ("lag", "delta"):
            extra = past if self.mode == "lag" else ((x - past) / 0.1).clamp(-5, 5)
            result = torch.cat([o, extra], 1)
        else:
            raise ValueError(self.mode)
        self.frames = torch.cat([self.frames[:, 1:], x[:, None]], 1)
        return result


class Temporal(Policy):
    def __init__(self, mode):
        super().__init__("feedback")
        self.feature = mode
        if mode in ("lag", "delta"):
            self.extra = nn.Linear(3, 4, bias=False)
            nn.init.zeros_(self.extra.weight)

    def forward(self, o):
        mu = super().forward(o[:, :13])
        return mu + self.extra(o[:, 13:]) if hasattr(self, "extra") else mu

    def value(self, o, priv):
        return super().value(o[:, :13], priv)


class Residual(Temporal):
    """An independent zero-output correction to a fixed C07 mean policy."""

    def __init__(self):
        super().__init__("raw")
        self.linear.requires_grad_(False)
        self.actor.requires_grad_(False)
        self.logstd.requires_grad_(False)
        self.residual = nn.Sequential(nn.Linear(13, 64), nn.Tanh(), nn.Linear(64, 4))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, o):
        return super().forward(o) + self.residual(o)


def restore(ck):
    model = Residual() if ck.get("residual") else Temporal(ck.get("feature", "raw"))
    model.load_state_dict(ck["model"])
    return model


class Rollout:
    """Cache next observations so collect() never advances history twice."""

    def __init__(self, env, mode):
        self.env = env
        self.history = History(mode)
        self.obs = self.history.step(env.observe())

    def observe(self):
        return self.obs

    def privileged(self):
        return self.env.privileged()

    def transition(self, a):
        obs, r, b, t = self.env.transition(a)
        self.obs = self.history.step(obs)
        return self.obs, r, b, t

    def reset(self, mask):
        self.env.reset(mask)
        raw = self.env.observe()
        if self.history.frames is not None:
            self.history.frames = torch.where(
                mask[:, None, None], raw[:, None, :3], self.history.frames
            )
        if self.history.mode in ("lag", "delta"):
            raw = torch.cat(
                [
                    raw,
                    (
                        raw[:, :3]
                        if self.history.mode == "lag"
                        else torch.zeros_like(raw[:, :3])
                    ),
                ],
                1,
            )
        self.obs = torch.where(mask[:, None], raw, self.obs)
