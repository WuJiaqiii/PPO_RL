"""Stationary virtual camera with synthetic markers and detector observations."""

import math

import torch


MOTIONS = ("static", "straight", "variable", "curve", "unseen")
ACTION_DIM = 2
STATE_DIM = 22 + len(MOTIONS)


class FramingBatch:
    def __init__(self, camera, scene, course, count, seed, history, device, step_limit=None):
        self.camera, self.scene, self.course = camera, scene, course
        self.count, self.device, self.history_length = count, device, history
        self.steps = min(scene["steps"], step_limit) if step_limit else scene["steps"]
        self.dt = scene["dt"]
        self.center_deg = scene["center_deg"]
        self.clock = 0
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.axis = torch.tensor((1.0, float(course["axes"] == 2)), device=device)
        def uniform(*shape):
            return torch.rand(shape, generator=self.rng, device=device)

        time = torch.linspace(0.0, 1.0, self.steps + 1, device=device)[:, None, None]
        motion = course["motion"]
        # Cooperative patterns on a stationary camera test stand. The metadata
        # records the corresponding legacy course type.
        phase = 2 * math.pi * uniform(1, count, 2)
        amplitude = math.radians(course["amplitude_deg"]) * (0.6 + 0.4 * uniform(1, count, 2))
        offset = math.radians(course["offset_deg"]) * (2 * uniform(1, count, 2) - 1)
        if motion == "static":
            shape = torch.zeros_like(time)
        elif motion == "straight":
            shape = (2 * time - 1) * torch.where(phase > math.pi, 1.0, -1.0)
        elif motion == "variable":
            shape = (2 * time.square() - 1) * torch.where(phase > math.pi, 1.0, -1.0)
        elif motion == "curve":
            shape = torch.sin(2 * math.pi * time + phase)
        else:
            shape = 0.6 * torch.sin(2 * math.pi * time.square() + phase) + 0.4 * torch.cos(4 * math.pi * time - phase)
        self.marker_parameters = torch.cat((phase[0] / (2 * math.pi), amplitude[0], offset[0]), dim=1)
        self.motion_context = torch.tensor((*(float(motion == name) for name in MOTIONS),
                                            course["noise_px"], course["dropout"]), device=device)
        self.marker = (offset + amplitude * shape) * self.axis
        if motion == "static":
            self.marker = self.marker.expand(self.steps + 1, -1, -1)
        self.pose = torch.zeros(count, 2, device=device)
        self.rate = torch.zeros_like(self.pose)
        self.last_action = torch.zeros_like(self.pose)
        self.history = torch.zeros(count, max(2, history), 3, device=device)
        self.visible = torch.zeros(count, device=device, dtype=torch.long)
        self.centered = torch.zeros_like(self.visible)
        self.blind = torch.zeros_like(self.visible)
        self.longest_blind = torch.zeros_like(self.visible)
        self.action_change = torch.zeros(count, device=device)
        self.errors = []
        self._observe()

    def _observe(self):
        target_pan, target_tilt = self.marker[self.clock].unbind(-1)
        pan, tilt = self.pose.unbind(-1)
        horizontal = target_pan - pan
        depth = target_tilt.cos() * horizontal.cos() * tilt.cos() + target_tilt.sin() * tilt.sin()
        right = target_tilt.cos() * horizontal.sin()
        down = target_tilt.cos() * horizontal.cos() * tilt.sin() - target_tilt.sin() * tilt.cos()
        forward = depth > 0
        normal = torch.stack((right, down), dim=-1) / depth.clamp_min(1e-6)[:, None]
        focal = normal.new_tensor((self.camera.fx, self.camera.fy))
        principal = normal.new_tensor((self.camera.cx, self.camera.cy))
        pixels = normal * focal + principal
        projected = self.camera.features(pixels, forward)
        self.in_frame = projected[:, 2].bool()
        self.error_deg = torch.rad2deg(torch.acos(depth.clamp(-1, 1)))
        dropout = torch.rand(self.count, generator=self.rng, device=self.device) < self.course["dropout"]
        noise = torch.randn(self.count, 2, generator=self.rng, device=self.device) * self.course["noise_px"]
        reading = self.camera.features(pixels + noise, self.in_frame & ~dropout)
        self.history = torch.cat((self.history[:, 1:], reading[:, None]), dim=1)

    def observe(self):
        return self.history[:, -self.history_length:].flatten(1)

    def critic_state(self):
        now = self.marker[self.clock]
        last = self.marker[max(0, self.clock - 1)]
        # Current rig and exhibit state, including the time and parameters that
        # define the active pattern. The Actor has a separate detector path.
        return torch.cat((self.pose, self.rate, self.last_action, now, (now - last) / self.dt,
                          self.pose.new_full((self.count, 1), self.clock / self.steps),
                          self.marker_parameters, self.axis.expand(self.count, -1),
                          self.motion_context.expand(self.count, -1), self.history[:, -1, 2:]), dim=1)

    def pd(self, teacher):
        frames = self.history[:, -2:]
        previous, current = frames.unbind(1)
        direction = current.new_tensor((1.0, -1.0))
        difference = torch.where(previous[:, 2:] > 0, (current[:, :2] - previous[:, :2]) / self.dt, 0.0)
        action = direction * (teacher["kp"] * current[:, :2] + teacher["kd"] * difference)
        return action.clamp(-1, 1) * self.axis * current[:, 2:]

    def step(self, action):
        if self.clock >= self.steps:
            raise RuntimeError("Cannot step a completed camera episode")
        applied = action.clamp(-1, 1) * self.axis
        expected = math.radians(self.scene["max_rate_deg_s"]) * applied
        response = 1.0 - math.exp(-self.dt / self.scene["response_s"])
        self.rate = self.rate.lerp(expected, response)
        self.pose = (self.pose + self.rate * self.dt).clamp(
            -math.radians(self.scene["limit_deg"]), math.radians(self.scene["limit_deg"]))
        change = (applied - self.last_action).square().mean(1)
        self.last_action = applied
        self.clock += 1
        self._observe()
        detection = self.history[:, -1, 2].bool()
        centered = self.in_frame & (self.error_deg <= self.center_deg)
        self.visible += detection
        self.centered += centered
        self.blind = torch.where(detection, 0, self.blind + 1)
        self.longest_blind = torch.maximum(self.longest_blind, self.blind)
        self.action_change += change
        self.errors.append(self.error_deg.masked_fill(~self.in_frame, float("nan")))
        # The score tracks actual framing, separate from detector availability.
        framing = self.error_deg / self.center_deg
        reward = torch.where(self.in_frame, 1.0 - 0.15 * framing.square().clamp_max(10), -1.0)
        return reward - 0.02 * change

    def cases(self):
        if self.clock != self.steps:
            raise RuntimeError("Scores are defined after a complete episode")
        visible = self.visible / self.clock
        centered = self.centered / self.clock
        p95 = torch.stack(self.errors).nanquantile(.95, dim=0)
        success = (centered >= self.course["min_centered"]) & (visible >= self.course["min_visible"])
        values = zip(success.tolist(), visible.tolist(), centered.tolist(), p95.tolist(),
                     self.longest_blind.tolist(), (self.action_change / self.clock).tolist())
        return [{"success": hit, "visible_fraction": seen, "centered_fraction": center,
                 "error_p95_deg": error if math.isfinite(error) else None,
                 "longest_loss_s": blind * self.dt, "mean_action_change": change}
                for hit, seen, center, error, blind, change in values]
