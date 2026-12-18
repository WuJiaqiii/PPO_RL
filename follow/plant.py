"""Single-camera platform, NED, 1 ms physics integration."""

import torch
from types import SimpleNamespace


def norm(x, dim=-1, keepdim=False):
    return torch.linalg.vector_norm(x, dim=dim, keepdim=keepdim)


def exp_so3(w, eye=None):
    # Rodrigues with stable small-angle formula; returns N,3,3.
    angle = norm(w)
    z = angle * angle
    a = torch.where(
        angle < 1e-4, 1 - z / 6 + z * z / 120, torch.sin(angle) / angle.clamp_min(1e-12)
    )
    b = torch.where(
        angle < 1e-4,
        0.5 - z / 24 + z * z / 720,
        (1 - torch.cos(angle)) / z.clamp_min(1e-12),
    )
    x, y, q = w.unbind(-1)
    zero = torch.zeros_like(x)
    k = torch.stack((zero, -q, y, q, zero, -x, -y, x, zero), -1).reshape(-1, 3, 3)
    eye = (
        torch.eye(3, device=w.device, dtype=w.dtype).unsqueeze(0)
        if eye is None
        else eye
    )
    return eye + a[:, None, None] * k + b[:, None, None] * torch.bmm(k, k)


class Plant:
    dt = 0.02
    physics_hz = 1000
    substeps = 20

    def __init__(self, n, device):
        self.n, self.device = n, torch.device(device)
        self._eye = torch.eye(3, device=self.device).expand(n, 3, 3).clone()
        self._rate_limits = torch.ones(3, device=self.device)
        self.cfg = {
            "physics": dict(
                hover_thrust=9.81,
                gravity=9.81,
                thrust_delta=3.0,
                thrust_min=6.81,
                thrust_max=12.81,
                substeps=self.substeps,
            )
        }
        z = torch.zeros(n, 3, device=self.device)
        self.u = SimpleNamespace(
            pos=z.clone(),
            vel=z.clone(),
            rate=z.clone(),
            rot=self._eye.clone(),
            thrust=torch.full((n,), 9.81, device=self.device),
            drag=torch.full((n,), 0.1, device=self.device),
            tau_rate=torch.full((n,), 0.12, device=self.device),
            tau_thrust=torch.full((n,), 0.12, device=self.device),
            mass_ratio=torch.ones(n, device=self.device),
        )

    def integrate(self, action, dt):
        u = self.u
        p = self.cfg["physics"]
        cmd_thrust = (p["hover_thrust"] + p["thrust_delta"] * action[:, 0]).clamp(
            p["thrust_min"], p["thrust_max"]
        )
        cmd_rate = action[:, 1:] * self._rate_limits
        h = dt / int(p["substeps"])
        for _ in range(int(p["substeps"])):
            u.rate = (
                u.rate + (cmd_rate - u.rate) * (1 - torch.exp(-h / u.tau_rate))[:, None]
            )
            u.thrust = u.thrust + (cmd_thrust - u.thrust) * (
                1 - torch.exp(-h / u.tau_thrust)
            )
            u.rot = torch.bmm(u.rot, exp_so3(u.rate * h, self._eye))
            a = -u.rot[:, :, 2] * (u.thrust / u.mass_ratio)[:, None]
            a[:, 2] += p["gravity"]
            a = a - u.drag[:, None] * u.vel * norm(u.vel)[:, None]
            u.vel = u.vel + a * h
            u.pos = u.pos + u.vel * h


class Hold(Plant):
    def __init__(self, n, device, seed, horizon):
        super().__init__(n, device)
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.horizon = horizon
        self.ref = torch.tensor([0.0, 0.0, -10.0], device=device)
        self.age = torch.zeros(n, dtype=torch.long, device=device)
        self.reset(torch.ones(n, dtype=torch.bool, device=device))

    def reset(self, mask):
        s = getattr(self, "initial_scale", 0.55)
        r = (2 * torch.rand(self.n, 11, generator=self.gen, device=self.device) - 1) * s
        u = self.u
        for k, val in dict(
            pos=self.ref + r[:, :3],
            vel=0.35 * r[:, 3:6],
            rot=exp_so3(0.2 * r[:, 6:9], self._eye),
            rate=torch.zeros_like(u.rate),
            thrust=torch.full_like(u.thrust, 9.81),
            tau_rate=0.12 + 0.05 * r[:, 9],
            tau_thrust=0.12 + 0.05 * r[:, 10],
        ).items():
            setattr(
                u,
                k,
                torch.where(
                    mask.view((-1,) + (1,) * (val.ndim - 1)), val, getattr(u, k)
                ),
            )
        self.age.masked_fill_(mask, 0)

    def observe(self):
        u = self.u
        R = u.rot
        angles = torch.stack((R[:, 2, 1], -R[:, 2, 0], R[:, 1, 0]), 1)
        return torch.cat(
            (u.pos - self.ref, u.vel, angles, u.rate, (u.thrust[:, None] - 9.81) / 3), 1
        )

    def privileged(self):
        return torch.stack((self.u.tau_rate, self.u.tau_thrust), 1) * 10

    def transition(self, a):
        if a.shape != (self.n, 4):
            raise ValueError("Expected N x 4")
        self.integrate(a.clamp(-1, 1), self.dt)
        self.age += 1
        o = self.observe()
        p, v, r = [t.square().sum(1) for t in Hold.observe(self)[:, :9].chunk(3, 1)]
        bad = (
            (p > getattr(self, "max_error_sq", 4))
            | (v > getattr(self, "max_speed_sq", 4))
            | (self.u.rot[:, 2, 2] < 0.866)
            | (self.u.rot[:, 0, 0] < 0.7)
        )
        return o, bad, self.age >= self.horizon
