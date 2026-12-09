"""Three-dimensional first-order simulation for preset references."""

import math

import torch

OBS_DIM = 10
ACTION_DIM = 3


def limits(scene):
    half = scene["horizontal_side_m"] / 2
    low, high = scene["altitude_m"]
    return (-half, -half, low), (half, half, high)


class ReferenceBatch:
    """Simulated navigation using only own state and a fixed reference."""

    def __init__(self, scene, course, count, seed, device, smoke=False):
        self.scene, self.course, self.count, self.device = scene, course, count, device
        self.dt, self.clock = scene["step_s"], 0
        full_steps = round(course["duration_s"] / self.dt)
        self.steps = min(8, full_steps) if smoke else full_steps
        points = torch.tensor(course["waypoints_m"], dtype=torch.float32, device=device)
        position = (torch.arange(self.steps + 1, device=device) / full_steps) * (len(points) - 1)
        segment = position.long().clamp_max(len(points) - 2)
        proportion = position - segment
        blend = proportion.square() * (3 - 2 * proportion)
        self.reference = torch.lerp(points[segment], points[segment + 1], blend[:, None])
        self.low, self.high = (points.new_tensor(edge) for edge in limits(scene))
        self.scale = points.new_tensor((scene["horizontal_speed_mps"],) * 2 + (scene["vertical_speed_mps"],))
        rand = torch.Generator(device=device).manual_seed(seed)
        initial_jitter = (torch.rand((count, 3), generator=rand, device=device) * 2 - 1)
        self.position = self.reference[0] + initial_jitter * points.new_tensor(scene["spawn_jitter_m"])
        self.velocity = torch.zeros_like(self.position)
        self.exited = torch.zeros(count, dtype=torch.bool, device=device)
        self.xy_errors, self.z_errors, self.speed_log = [], [], []
        self.min_height = self.position[:, 2].clone()
        self.max_height = self.min_height.clone()

    def reference_velocity(self):
        index = min(self.clock, self.steps - 1)
        return (self.reference[index + 1] - self.reference[index]) / self.dt

    def observations(self):
        """Relative reference and own motion only. Absolute site coordinates stay internal."""
        difference = self.reference[self.clock] - self.position
        velocity = self.reference_velocity().expand_as(self.position)
        time = self.position.new_full((self.count, 1), self.clock / self.steps)
        return torch.cat((difference, self.velocity, velocity, time), dim=1)

    def pd(self):
        difference = self.reference[self.clock] - self.position
        velocity = self.reference_velocity()
        return ((velocity + self.scene["teacher"]["kp"] * difference
                 - self.scene["teacher"]["kd"] * (self.velocity - velocity)) / self.scale).clamp(-1, 1)

    def step(self, action):
        if self.clock >= self.steps:
            raise RuntimeError("The reference episode is complete")
        command = action.clamp(-1, 1) * self.scale
        horizontal, vertical = command[:, :2], command[:, 2:]
        limit = self.scale[0]
        horizontal = horizontal * (limit / horizontal.norm(dim=1, keepdim=True).clamp_min(limit))
        coefficient = 1.0 - math.exp(-self.dt / self.scene["response_s"])
        self.velocity = self.velocity.lerp(torch.cat((horizontal, vertical), dim=1), coefficient)
        self.position = self.position + self.velocity * self.dt
        self.clock += 1
        self.exited |= ((self.position < self.low) | (self.position > self.high)).any(dim=1)
        self.min_height = torch.minimum(self.min_height, self.position[:, 2])
        self.max_height = torch.maximum(self.max_height, self.position[:, 2])
        error = self.position - self.reference[self.clock]
        horizontal_error, vertical_error = error[:, :2].norm(dim=1), error[:, 2].abs()
        self.xy_errors.append(horizontal_error)
        self.z_errors.append(vertical_error)
        self.speed_log.append(self.velocity.norm(dim=1))
        normalized = ((horizontal_error / self.scene["horizontal_tolerance_m"]).square()
                      + (vertical_error / self.scene["vertical_tolerance_m"]).square())
        return -normalized.clamp_max(6) - 3 * self.exited

    def cases(self):
        xy, z = torch.stack(self.xy_errors), torch.stack(self.z_errors)
        in_band = (xy <= self.scene["horizontal_tolerance_m"]) & (z <= self.scene["vertical_tolerance_m"])
        coverage = in_band.float().mean(dim=0)
        success = (coverage >= self.course["min_in_band"]) & in_band[-1] & ~self.exited
        worst = (xy.square() + z.square()).sqrt().amax(dim=0)
        columns = [value.tolist() for value in (
            success, self.exited, coverage, xy.square().mean(dim=0).sqrt(),
            z.square().mean(dim=0).sqrt(), (xy[-1].square() + z[-1].square()).sqrt(),
            worst, torch.stack(self.speed_log).amax(dim=0), self.min_height, self.max_height)]
        keys = ("success", "out_of_bounds", "in_band_fraction", "horizontal_rms_m", "altitude_rms_m",
                "terminal_error_m", "peak_error_m", "peak_speed_mps", "min_altitude_m", "max_altitude_m")
        return [dict(zip(keys, values)) for values in zip(*columns)]
