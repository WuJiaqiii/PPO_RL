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
