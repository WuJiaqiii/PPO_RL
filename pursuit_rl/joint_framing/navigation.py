"""Planar motion simulator with reference-only observations and commands."""

import math

import torch

OBS_DIM = 7
ROUTES = ("hold", "line", "curve")


class NavigationBatch:
    """Bounded synthetic translation at fixed altitude on a preset reference."""

    def __init__(self, scene, course, count, steps, seed, device):
        self.scene, self.course = scene, course
        self.count, self.steps, self.device = count, steps, device
        self.clock = 0
        self.dt = scene["dt"]
        rng = torch.Generator(device=device).manual_seed(seed)
        time = torch.linspace(0, 1, steps + 1, device=device)[:, None, None]
        sign = torch.where(torch.rand((1, count, 2), generator=rng, device=device) < .5, -1.0, 1.0)
        length = course["span"]
        distance = (3 - 2 * time) * time.square()
        horizontal = distance * length
        lateral = .25 * length * torch.sin(math.pi * distance) if course["route"] == "curve" else torch.zeros_like(time)
        self.reference = sign * torch.cat((horizontal, lateral), dim=2)
        self.position = .28 * (2 * torch.rand((count, 2), generator=rng, device=device) - 1)
        self.velocity = torch.zeros_like(self.position)
        self.errors = []
        self.tolerance = scene["tolerance"]

    def reference_velocity(self):
        index = min(self.clock, self.steps - 1)
        return (self.reference[index + 1] - self.reference[index]) / self.dt

    def observe(self):
        return torch.cat((self.reference[self.clock] - self.position, self.velocity,
                          self.reference_velocity(),
                          self.position.new_full((self.count, 1), self.clock / self.steps)), dim=1)

    def critic_state(self):
        return self.observe()

    def pd(self, teacher):
        error = self.reference[self.clock] - self.position
        target_velocity = self.reference_velocity()
        command = target_velocity + teacher["kp"] * error - teacher["kd"] * (self.velocity - target_velocity)
        return (command / self.scene["velocity_scale"]).clamp(-1, 1)

    def step(self, action):
        if self.clock == self.steps:
            raise RuntimeError("Navigation episode is complete")
        command = action.clamp(-1, 1) * self.scene["velocity_scale"]
        coefficient = 1 - math.exp(-self.dt / self.scene["response_s"])
        self.velocity = self.velocity.lerp(command, coefficient)
        self.position = self.position + self.velocity * self.dt
        self.clock += 1
        error = (self.position - self.reference[self.clock]).norm(dim=1)
        self.errors.append(error)
        return -(error / self.tolerance).square().clamp_max(4)

    def cases(self):
        errors = torch.stack(self.errors)
        band = (errors <= self.tolerance).float().mean(0)
        success = (band >= self.course["min_in_band"]) & (errors[-1] <= self.tolerance)
        return [{"success": bool(hit), "in_band_fraction": rate, "error_rms": rms, "final_error": end}
                for hit, rate, rms, end in zip(success.tolist(), band.tolist(),
                    errors.square().mean(0).sqrt().tolist(), errors[-1].tolist())]
