"""Batched filming with paired motion, launch poses and disturbances."""

import numpy as np
import torch
from .plant import Plant, exp_so3


def conditions(p):
    return [(profile, d) for profile in ("native", "ideal") for d in p[profile]]


class LongCampaign(Plant):
    def __init__(self, c, blocks, seed, device, mode="test"):
        p = c["long_range"]
        fit = p["fit"]
        self.training = mode == "train"
        self.airframe = c.get("airframe")
        if c.get("motion_profile") != "fixedwing":
            raise ValueError("this branch supports only the fixedwing task")
        campaign = c.get("campaign", {})
        self.target_speed = float(campaign.get("target_speed_mps", 100.0))
        self.initial_speed = campaign.get("initial_speed_mps")
        self.initial_attitude = [float(v) for v in campaign.get("initial_attitude_deg", [0.0, 0.0, 0.0])]
        self.initial_offset_scale = float(campaign.get("initial_offset_scale", 1.0))
        self.initial_velocity_aligned = bool(campaign.get("initial_velocity_aligned", False))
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
        families = c["campaign"]["families"] + (
            c["campaign"]["unseen"] if mode == "test" else []
        )
        world = c["world"]
        camera = world["camera"]
        original = camera["min_px"]
        self.camera_mode = str(camera.get("mode", "world")).lower()
        if self.camera_mode not in ("world", "body", "gimbal", "gimbal_servo"):
            raise ValueError("camera.mode must be world, body, gimbal or gimbal_servo")
        self.gimbal_pan = float(np.radians(camera.get("gimbal_pan_deg", 75.0)))
        self.gimbal_tilt = float(np.radians(camera.get("gimbal_tilt_deg", 55.0)))
        self.gimbal_servo_rate = float(np.radians(camera.get("gimbal_servo_rate_deg_s", 120.0)))
        self.gimbal_servo_accel = float(np.radians(camera.get("gimbal_servo_accel_deg_s2", 600.0)))
        self.gimbal_servo_gain = float(camera.get("gimbal_servo_gain", 8.0))
        self.gimbal_ff_gain = float(camera.get("gimbal_servo_feedforward", 0.0))
        self.shadow = bool(c.get("diagnostics", {}).get("shadow", False))
        self.horizon = seconds * 50
        from .fixedwing_motion import draw as draw_fn
        draws = [
            draw_fn(f, seed, i, self.horizon, self.target_speed)
            for f in families for i in range(samples)
        ]
        self.info = [q for _, q in draws]
        n = len(draws)
        self.starts = list(c.get("start_modes", ["rest", "matched"]))
        if not self.starts or any(s not in ("rest", "matched") for s in self.starts):
            raise ValueError("start_modes must contain rest and/or matched")
        self.copies = len(self.starts) * len(blocks)
        super().__init__(n * self.copies, device)
        self.gimbal_pan_angle = torch.zeros(self.n, device=device)
        self.gimbal_tilt_angle = torch.zeros(self.n, device=device)
        self.gimbal_pan_rate = torch.zeros(self.n, device=device)
        self.gimbal_tilt_rate = torch.zeros(self.n, device=device)
        self.gimbal_pan_des_prev = torch.zeros(self.n, device=device)
        self.gimbal_tilt_des_prev = torch.zeros(self.n, device=device)
        self.gimbal_ff_init = torch.zeros(self.n, dtype=torch.bool, device=device)
        self.camera_body_rot = (
            torch.eye(3, device=device).expand(self.n, 3, 3).clone()
        )
        if self.airframe:
            for key in (
                "hover_thrust", "gravity", "thrust_delta", "thrust_min",
                "thrust_max", "substeps",
            ):
                if key in self.airframe:
                    self.cfg["physics"][key] = self.airframe[key]
            if "rate_limit_rad_s" in self.airframe:
                self._rate_limits.fill_(float(self.airframe["rate_limit_rad_s"]))
        self.hover_thrust = self.cfg["physics"]["hover_thrust"]
        self.thrust_delta = self.cfg["physics"]["thrust_delta"]
        envelope = c.get("envelope", {})
        self.max_tilt_cos = float(np.cos(np.radians(envelope.get("max_tilt_deg", 30.0))))
        self.min_heading_cos = float(envelope.get("min_heading_cos", 0.7))
        if c.get("backend") != "airlib":
            raise ValueError("fixed-wing capture requires backend: airlib")
        from .airlib import FixedWingFleet
        self.fleet = FixedWingFleet(self.n)
        self.wind_scale = c["wind_mps"]
        self.ignore_visibility = bool(
            c.get("capture", {}).get("require_visible", True) is False
        )
        self.age = torch.zeros(self.n, dtype=torch.long, device=device)
        self.limits = torch.tensor(world["bounds_m"], device=device)
        self.gap = torch.full((self.n,), float(c["gap"]), device=device)
        self.near_limit = world["min_range"]
        self.max_speed_sq = world["speed_limit"] ** 2
        self.soft_speed = c.get("soft_speed")
        if self.soft_speed:
            self.over_ticks = torch.zeros_like(self.age)
        w, h = camera["resolution"]
        self.res = torch.tensor([w, h], device=device)
        self.projection = tuple(
            torch.full_like(self.gap, float(v))
            for v in [camera["focal_px"] / w, camera["focal_px"] / h, camera["target_m"]]
        )
        self.wind = torch.zeros_like(self.gap)
        self.rng = torch.Generator(device=device).manual_seed(seed + 6001)
        self.center_sigma = c.get("center_sigma_px", 0.)
        if self.center_sigma:
            self.center_rng = torch.Generator(device=device).manual_seed(seed + 73511)
        self.pixel_rng = torch.Generator(device=device).manual_seed(seed + 61003)
        self.noise_px = torch.zeros(self.n, 4, device=device)
        start_index = torch.arange(self.n, device=device) // n % len(self.starts)
        self.matched = (
            start_index == self.starts.index("matched")
            if "matched" in self.starts
            else torch.zeros_like(start_index, dtype=torch.bool)
        )
        self.start, self.u.pos = self.initialize(n, seed, world)
        self.ref = self.start.clone()
        self.paths = torch.as_tensor(
            np.stack([x for x, _ in draws], axis=1), device=device
        )

        def field(name):
            return torch.tensor([q[name] for q in self.info], device=device).repeat(
                self.copies
            )

        self.initial_depth = field("depth")
        shift = self.u.pos - self.ref
        shift[:, 0] = self.gap - self.initial_depth
        shift[:, 1:] *= self.initial_depth[:, None] / 10
        shift[:, 1:] *= self.initial_offset_scale
        self.u.pos = self.ref + shift
        self.u.drag = field("drag")
        self.after = field("final_drag")
        self.u.mass_ratio = field("mass")
        if self.airframe:
            drag_value = float(self.airframe.get("drag", self.u.drag[0]))
            if c.get("backend") == "airlib":
                drag_value = float(self.airframe.get("airlib_drag_index", 0.1))
            self.u.drag.fill_(drag_value)
            self.after.fill_(drag_value)
            self.u.mass_ratio.fill_(float(self.airframe.get("mass", 1.0)))
            if "tau_rate" in self.airframe:
                self.u.tau_rate.fill_(float(self.airframe["tau_rate"]))
            if "tau_thrust" in self.airframe:
                self.u.tau_thrust.fill_(float(self.airframe["tau_thrust"]))
        self.gust_amp = field("gust")
        self.wind_phase = field("phase")
        if self.fleet:
            # Rate feedback time scale and AirLib rotor filter, critic only.
            self.u.tau_rate.fill_(1 / 16)
            self.u.tau_thrust.fill_(0.005)
        self.delays = field("delay_steps")
        disturbance = c.get("disturbance", {})
        if "actuator_delay_steps" in disturbance:
            self.delays.fill_(int(disturbance["actuator_delay_steps"]))
        if "gust_amp" in disturbance:
            self.gust_amp.fill_(float(disturbance["gust_amp"]))
        if "wind_phase_deg" in disturbance:
            self.wind_phase.fill_(float(disturbance["wind_phase_deg"]) * 3.141592653589793 / 180.0)
        self.index = torch.arange(self.n, device=device)
        self.buffer = torch.zeros(4, self.n, 4, device=device)
        self.tick = 0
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
        self.start[:, 0] = float(world.get("start_x_m", -1220.0))
        self.start[:, 1] *= float(world.get("start_y_scale", 0.35))
        if "start_z_m" in world:
            self.start[:, 2] = float(world["start_z_m"])
        else:
            self.start[:, 2] = self.start[:, 2].clamp(-145.0, -90.0)
        self.ref = self.start.clone()
        self.u.pos = self.ref + shift
        first = (self.start + self.paths[1].repeat(self.copies, 1) - self.ref) / self.dt
        self.u.vel = torch.where(self.matched[:, None], first, 0.0)
        if c.get("airborne_start", False):
            self.u.vel = first
        if self.initial_speed is not None:
            speed = self.u.vel.norm(dim=1, keepdim=True).clamp_min(1.0)
            self.u.vel = self.u.vel * (float(self.initial_speed) / speed)
        if self.initial_velocity_aligned:
            speed = self.u.vel.norm(dim=1, keepdim=True).clamp_min(1.0)
            self.u.vel = self.u.rot[:, :, 0] * speed
        if self.camera_mode == "gimbal_servo":
            target = self.ref.clone()
            target[:, 0] += self.gap
            rel_body = torch.bmm(
                self.u.rot.transpose(1, 2), (target - self.u.pos).unsqueeze(2)
            ).squeeze(2)
            pan0 = torch.atan2(rel_body[:, 1], rel_body[:, 0])
            tilt0 = torch.atan2(
                rel_body[:, 2], rel_body[:, :2].norm(dim=1).clamp_min(1e-6)
            )
            self.gimbal_pan_angle = pan0.clamp(-self.gimbal_pan, self.gimbal_pan)
            self.gimbal_tilt_angle = tilt0.clamp(-self.gimbal_tilt, self.gimbal_tilt)
            self.gimbal_pan_des_prev = pan0
            self.gimbal_tilt_des_prev = tilt0
            self.gimbal_ff_init = torch.ones_like(self.gimbal_ff_init)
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

    def initialize(self, n, seed, world):
        # Sample once per motion, then pair every depth, start and controller.
        def tile(x):
            return x.repeat((self.copies,) + (1,) * (x.ndim - 1))

        # Preserve the seed sequence used for the original two initialization draws.
        gen = torch.Generator(device=self.device).manual_seed(seed)
        torch.rand(n, 11, generator=gen, device=self.device)
        r = (2 * torch.rand(n, 11, generator=gen, device=self.device) - 1) * 0.55
        self.u.rot = tile(exp_so3(0.2 * r[:, 6:9], self._eye[:n]))
        if any(self.initial_attitude):
            offset = exp_so3(
                torch.tensor([self.initial_attitude], device=self.device)
                * (3.141592653589793 / 180.0),
                self._eye[:1],
            )
            self.u.rot = torch.bmm(offset.expand(self.n, 3, 3), self.u.rot)
        self.u.tau_rate = tile(0.12 + 0.05 * r[:, 9])
        self.u.tau_thrust = tile(0.12 + 0.05 * r[:, 10])
        geo = torch.Generator(device=self.device).manual_seed(seed + 51272)
        q = torch.rand(n, 8, generator=geo, device=self.device)
        lo, hi = world["altitude_m"]
        base = torch.stack(
            [
                -0.40 * self.limits[0] + 0.10 * self.limits[0] * q[:, 0],
                (q[:, 1] - 0.5) * self.limits[1] * 0.7,
                -lo - (hi - lo) * q[:, 2],
            ],
            1,
        )
        # Reference projection at 10 m, retaining the same float32 roundoff.
        d = 10 + q[:, 3] * 40
        origin = r.new_tensor([0, 0, -10])
        shift = (origin + r[:, :3]) - origin
        shift[:, 0] = self.gap[:n] - d
        shift[:, 1:] *= d[:, None] * 0.25
        pos = base + shift
        depth = self.gap[:n] + base[:, 0] - pos[:, 0]
        pos[:, 0] = base[:, 0] + self.gap[:n] - 10
        pos[:, 1:] = base[:, 1:] + (pos[:, 1:] - base[:, 1:]) * (10 / depth)[:, None]
        return tile(base), tile(pos)

    def measure(self):
        # Synthetic sensor and scorer see world geometry.  "world" preserves
        # the original Batch2x stabilised +X camera; "body" is a nose camera;
        # "gimbal" is an ideal target-tracking two-axis gimbal with limits.
        fx, fy, size = self.projection
        target = self.ref.clone()
        target[:, 0] += self.gap
        rel_world = target - self.u.pos
        self.range = rel_world.norm(dim=1)
        self.err = (self.ref - self.u.pos).norm(dim=1)
        self.visible = torch.ones(self.n, dtype=torch.bool, device=self.device)
        if self.camera_mode == "world":
            rel = self.ref - self.u.pos
            d = rel[:, 0] + self.gap
            rel_cam = torch.stack((d, rel[:, 1], rel[:, 2]), 1)
            front = d > 0
            gimbal_ok = None
        else:
            R = self.u.rot
            rel_body = torch.bmm(R.transpose(1, 2), rel_world.unsqueeze(2)).squeeze(2)
            if self.camera_mode == "body":
                rel_cam = rel_body
                front = rel_body[:, 0] > 0
                gimbal_ok = None
            elif self.camera_mode == "gimbal_servo":
                pan_des = torch.atan2(rel_body[:, 1], rel_body[:, 0])
                tilt_des = torch.atan2(
                    rel_body[:, 2], rel_body[:, :2].norm(dim=1).clamp_min(1e-6)
                )
                err_pan = torch.atan2(
                    torch.sin(pan_des - self.gimbal_pan_angle),
                    torch.cos(pan_des - self.gimbal_pan_angle),
                )
                err_tilt = tilt_des - self.gimbal_tilt_angle
                ff_pan = torch.atan2(
                    torch.sin(pan_des - self.gimbal_pan_des_prev),
                    torch.cos(pan_des - self.gimbal_pan_des_prev),
                ) / self.dt
                ff_tilt = (tilt_des - self.gimbal_tilt_des_prev) / self.dt
                ff_pan = torch.where(self.gimbal_ff_init, ff_pan, torch.zeros_like(ff_pan))
                ff_tilt = torch.where(self.gimbal_ff_init, ff_tilt, torch.zeros_like(ff_tilt))
                rate_pan_cmd = (
                    self.gimbal_servo_gain * err_pan + self.gimbal_ff_gain * ff_pan
                ).clamp(-self.gimbal_servo_rate, self.gimbal_servo_rate)
                rate_tilt_cmd = (
                    self.gimbal_servo_gain * err_tilt + self.gimbal_ff_gain * ff_tilt
                ).clamp(-self.gimbal_servo_rate, self.gimbal_servo_rate)
                self.gimbal_pan_des_prev = pan_des
                self.gimbal_tilt_des_prev = tilt_des
                self.gimbal_ff_init = torch.ones_like(self.gimbal_ff_init)
                self.gimbal_pan_rate = (
                    self.gimbal_pan_rate
                    + (rate_pan_cmd - self.gimbal_pan_rate).clamp(
                        -self.gimbal_servo_accel * self.dt,
                        self.gimbal_servo_accel * self.dt,
                    )
                )
                self.gimbal_tilt_rate = (
                    self.gimbal_tilt_rate
                    + (rate_tilt_cmd - self.gimbal_tilt_rate).clamp(
                        -self.gimbal_servo_accel * self.dt,
                        self.gimbal_servo_accel * self.dt,
                    )
                )
                new_pan = self.gimbal_pan_angle + self.gimbal_pan_rate * self.dt
                new_tilt = self.gimbal_tilt_angle + self.gimbal_tilt_rate * self.dt
                self.gimbal_pan_angle = new_pan.clamp(-self.gimbal_pan, self.gimbal_pan)
                self.gimbal_tilt_angle = new_tilt.clamp(-self.gimbal_tilt, self.gimbal_tilt)
                self.gimbal_pan_rate = torch.where(
                    new_pan.abs() >= self.gimbal_pan, torch.zeros_like(self.gimbal_pan_rate), self.gimbal_pan_rate
                )
                self.gimbal_tilt_rate = torch.where(
                    new_tilt.abs() >= self.gimbal_tilt, torch.zeros_like(self.gimbal_tilt_rate), self.gimbal_tilt_rate
                )
                cp, sp = torch.cos(self.gimbal_pan_angle), torch.sin(self.gimbal_pan_angle)
                ct, st = torch.cos(self.gimbal_tilt_angle), torch.sin(self.gimbal_tilt_angle)
                zeros = torch.zeros_like(cp)
                ones = torch.ones_like(cp)
                rz = torch.stack(
                    (
                        torch.stack((cp, -sp, zeros), dim=-1),
                        torch.stack((sp, cp, zeros), dim=-1),
                        torch.stack((zeros, zeros, ones), dim=-1),
                    ),
                    dim=-2,
                )
                ry = torch.stack(
                    (
                        torch.stack((ct, zeros, -st), dim=-1),
                        torch.stack((zeros, ones, zeros), dim=-1),
                        torch.stack((st, zeros, ct), dim=-1),
                    ),
                    dim=-2,
                )
                self.camera_body_rot = torch.bmm(rz, ry)
                rel_cam = torch.bmm(
                    self.camera_body_rot.transpose(1, 2), rel_body.unsqueeze(2)
                ).squeeze(2)
                front = rel_cam[:, 0] > 0
                gimbal_ok = None
            else:
                pan = torch.atan2(rel_body[:, 1], rel_body[:, 0])
                tilt = torch.atan2(
                    rel_body[:, 2], rel_body[:, :2].norm(dim=1).clamp_min(1e-6)
                )
                gimbal_ok = (
                    (rel_body[:, 0] > 0)
                    & (pan.abs() <= self.gimbal_pan)
                    & (tilt.abs() <= self.gimbal_tilt)
                )
                rel_cam = torch.where(
                    gimbal_ok[:, None],
                    torch.stack(
                        (self.range, torch.zeros_like(self.range), torch.zeros_like(self.range)), 1
                    ),
                    rel_body,
                )
                front = gimbal_ok
        z = rel_cam[:, 0].clamp_min(0.01)
        self.box = torch.stack(
            (
                0.5 + fx * rel_cam[:, 1] / z,
                0.5 + fy * rel_cam[:, 2] / z,
                fx * size / z,
                fy * size / z,
            ),
            1,
        )
        self.visible = front & (
            (self.box[:, :2] - 0.5).abs() + self.box[:, 2:] / 2 <= 0.5
        ).all(1)
        self.visible &= self.box[:, 2] * self.res[0] >= self.min_pixels
        self.fov_margin = torch.minimum(
            0.5 - (self.box[:, 0] - 0.5).abs() - self.box[:, 2] / 2,
            0.5 - (self.box[:, 1] - 0.5).abs() - self.box[:, 3] / 2,
        )
        self.sensed = self.box
        if self.center_sigma:
            # Camera error does not change ground truth, visibility or scoring.
            jitter = torch.randn(len(self.info), 2, device=self.device, generator=self.center_rng)
            self.sensed = self.box.clone()
            self.sensed[:, :2] += jitter.repeat(self.copies, 1) * self.center_sigma / self.res

    def observe(self):
        u = self.u
        R = u.rot
        angles = torch.stack((R[:, 2, 1], -R[:, 2, 0], R[:, 1, 0]), 1)
        box = self.sensed
        fx, fy, size = self.projection
        depth = size / ((box[:, 2] / fx + box[:, 3] / fy) * 0.5)
        err = torch.stack(
            [
                self.gap - depth,
                (0.5 - box[:, 0]) * depth / fx,
                (0.5 - box[:, 1]) * depth / fy,
            ],
            1,
        )
        # Saturate only the policy input. Scoring retains the full metric error.
        budget = (
            0.75
            + 1.25 * self.u.vel[:, :2].norm(dim=1, keepdim=True)
            + (0.48 * self.age[:, None] * self.dt).clamp_max(3.0)
        ).clamp_max(9)
        xy = err[:, :2] * (
            budget / err[:, :2].norm(dim=1, keepdim=True).clamp_min(1e-5)
        ).clamp_max(1.0)
        target = self.ref.clone()
        target[:, 0] += self.gap
        raw_true = self.u.pos - target
        if self.camera_mode == "body":
            raw_estimate = torch.bmm(R, err.unsqueeze(2)).squeeze(2)
        elif self.camera_mode == "gimbal_servo":
            raw_estimate = torch.bmm(
                torch.bmm(R, self.camera_body_rot), err.unsqueeze(2)
            ).squeeze(2)
        elif self.camera_mode == "gimbal":
            raw_estimate = raw_true
        else:
            raw_estimate = err
        if self.shadow:
            raw_estimate = raw_true
        seen = self.visible | self.shadow
        self.raw = torch.where(seen[:, None], raw_estimate, 0.0)
        capped = torch.cat([xy, err[:, 2:].clamp(-2, 2)], 1)
        return torch.cat([
            torch.where(self.visible[:, None], capped, 0.0),
            u.vel, angles, u.rate, (u.thrust[:, None] - self.hover_thrust) / self.thrust_delta,
        ], 1)

    def transition(self, command):
        prev = self.err
        delta = self.ref - self.u.pos
        self.buffer[self.tick % 4] = command
        self.applied = self.buffer[(self.tick - self.delays) % 4, self.index]
        if self.tick == self.shift_step:
            self.u.drag = self.after
        t = self.tick * self.dt
        gust = self.gust_amp * (self.wind_phase + 1.6 * t).sin()
        if not self.fleet:
            self.u.vel[:, 1] += self.dt * gust
        self.tick += 1
        # Auxiliary critic channels only. Independent of camera jitter.
        self.noise_px = (
            torch.randn(
                self.n // self.copies, 4, device=self.device, generator=self.pixel_rng
            )
            .repeat(self.copies, 1)
            .clamp(-3, 3)
        )
        if self.training:
            self.ref = self.start + self.paths[self.age + 1, self.path_index]
        else:
            self.ref = self.start + self.paths[self.tick].repeat(self.copies, 1)
        noise = torch.rand(len(self.info), device=self.device, generator=self.rng)
        self.wind = 0.94 * self.wind + 0.1 * (2 * noise.repeat(self.copies) - 1)
        noise_y = self.wind.clamp(-0.4, 0.4)
        if self.fleet:
            self.fleet.step(self.u, self.applied.clamp(-1, 1), self.wind_scale * (noise_y + gust))
        else:
            self.u.vel[:, 1] += self.dt * noise_y
            self.integrate(self.applied.clamp(-1, 1), self.dt)
        self.age += 1
        self.measure()
        obs = self.observe()
        self.relative_velocity = (self.ref - self.u.pos - delta) / self.dt
        target = self.ref.clone()
        target[:, 0] += self.gap

        def outside(pos):
            return (
                (pos[:, :2].abs() > self.limits[:2] / 2).any(1)
                | (pos[:, 2] > 0)
                | (pos[:, 2] < -self.limits[2])
            )

        self.outside = outside(self.u.pos) | outside(target)
        speed_sq = self.u.vel.square().sum(1)
        self.over = speed_sq > self.max_speed_sq
        self.speed_bad = self.over
        if self.soft_speed:
            self.over_ticks = torch.where(self.over, self.over_ticks + 1, 0)
            self.hard = speed_sq > self.soft_speed["hard_mps"] ** 2
            self.speed_bad = self.hard | (self.over_ticks >= self.soft_speed["ticks"])
        bad = (
            self.outside
            | ((~self.visible) & (not self.shadow) & (not self.ignore_visibility))
            | (self.range < self.near_limit)
            | (self.err > self.error_limit)
            | ((self.u.pos - self.ref).square().sum(1) > self.max_error_sq)
            | self.speed_bad
            | (self.u.rot[:, 2, 2] < self.max_tilt_cos)
            | (self.u.rot[:, 0, 0] < self.min_heading_cos)
        )
        progress = ((prev - self.err) / self.dt).clamp(-6, 6)
        cost = (self.err / 3).square().log1p()
        reward = (
            1
            - 0.25 * cost
            + 0.2 * progress
            - 0.02 * self.applied.square().sum(1)
            - 3 * obs[:, 6:9].square().sum(1)
            - 15 * bad
        )
        return obs, reward, bad, self.age >= self.horizon

    def reset(self, mask):
        # Only training slots reset. Preserve the clock and history of other lanes.
        for k, v in self.initial.items():
            old = getattr(self.u, k)
            setattr(
                self.u,
                k,
                torch.where(mask.reshape((-1,) + (1,) * (v.ndim - 1)), v, old),
            )
        if self.fleet:
            self.fleet.pending |= mask
        self.ref = torch.where(mask[:, None], self.start, self.ref)
        if self.soft_speed:
            self.over_ticks.masked_fill_(mask, 0)
        self.age.masked_fill_(mask, 0)
        self.wind.masked_fill_(mask, 0.0)
        self.buffer.masked_fill_(mask[None, :, None], 0.0)
        if self.camera_mode == "gimbal_servo":
            self.gimbal_pan_angle.masked_fill_(mask, 0.0)
            self.gimbal_tilt_angle.masked_fill_(mask, 0.0)
            self.gimbal_pan_rate.masked_fill_(mask, 0.0)
            self.gimbal_tilt_rate.masked_fill_(mask, 0.0)
            self.gimbal_pan_des_prev.masked_fill_(mask, 0.0)
            self.gimbal_tilt_des_prev.masked_fill_(mask, 0.0)
            self.gimbal_ff_init.masked_fill_(mask, False)
            self.camera_body_rot[mask] = torch.eye(
                3, device=self.device, dtype=self.camera_body_rot.dtype
            )
        self.measure()
