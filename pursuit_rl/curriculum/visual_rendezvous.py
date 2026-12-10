"""Visual rendezvous task: monocular detection input and direct CTBR control.

This module adapts the archived flight environment used by Course 19 without
changing the plant:

* the actor observes only delayed own state, gimbal/vehicle proprioception, the
  last CTBR command, task context, and a short history of monocular detector
  features (bearing, apparent size, validity);
* the critic observes the privileged simulator state (true target state, wind,
  drag, actuator randomisation, ...);
* the actor outputs four normalized CTBR commands which are stepped through the
  original 1 kHz plant and the original boundary / safety logic.

The archived ``CourseBatch.step`` maps a three-axis velocity command to CTBR.
``attach_ctbr`` replaces that mapping for this task with a direct CTBR step.
"""

from copy import deepcopy
from types import MethodType

import math
import torch

from pursuit_rl.curriculum.controllers import bounded_action, observed_state
from pursuit_rl.curriculum.rewards import RewardState
from pursuit_rl.perception.monocular import (
    CameraIntrinsics,
    detection_features,
    world_to_body,
)
from pursuit_rl.simulation.rescue_control import action_to_ctbr
from pursuit_rl.simulation.torch_backend import segment_hit


ACTION_DIM = 4
HISTORY = 3
OBSERVATION_DIM = 32
CRITIC_DIM = 48
SCHEMA = "visual-ctbr-rendezvous-v1"
FIXED = "fixed_rendezvous"
MOVING = "moving_rendezvous"


def _step_ctbr(self, action):
    """Direct CTBR step for the archived ``CourseBatch``.

    Mirrors ``CourseBatch.step`` but sends the four normalized CTBR channels to
    ``plant._pursuer_step`` instead of converting a velocity command first.
    Boundary and spacing checks remain in the original physics substeps.
    """
    if not isinstance(action, torch.Tensor):
        raise ValueError("CTBR actions must be tensors")
    device, dtype = self.vehicle.pos.device, self.vehicle.pos.dtype
    action = action.to(device=device, dtype=dtype).clamp(-1, 1)
    if action.shape != (self.plant.n, 4):
        raise ValueError(f"Expected CTBR actions with shape ({self.plant.n}, 4)")

    self.plant.air_velocity = self.wind[self.clock]
    marker = None if self.marker is None else self.marker[self.clock]
    if marker is not None:
        delta = (self.marker[self.clock + 1] - marker) / self.substeps

    for i in range(self.substeps):
        live = self.active
        command = torch.where(live[:, None], action, torch.zeros_like(action))
        self.plant._pursuer_step(command, self.physics_step)

        position = self.vehicle.pos
        altitude = -position[:, 2]
        outside = (
            (position[:, :2].abs() > self.boundary).any(dim=1)
            | (altitude < self.altitude[0])
            | (altitude > self.altitude[1])
        )
        self.boundary_exits |= live & outside
        live = live & ~outside
        if marker is not None:
            close = (position - marker - (i + 1) * delta).norm(dim=1) < self.settings[
                "minimum_spacing_stop_m"
            ]
            self.spacing_stops |= live & close
            live = live & ~close
        self.active = live

    self.clock += 1
    if self.task == FIXED:
        at_waypoint = (self.vehicle.pos - self.pos[-1]).norm(dim=1) <= self.settings[
            "success_radius_m"
        ]
        arrived = self.active & at_waypoint
        self.arrival_tick[arrived] = self.clock
        self.arrival_speed[arrived] = self.vehicle.vel[arrived].norm(dim=1)
        self.active = self.active & ~arrived

    if self.clock > self.warmup:
        error = (self.pos[self.clock] - self.vehicle.pos).norm(dim=1)
        self.errors_by_tick.append(error.masked_fill(~self.active, float("nan")))

    self.update_observation()


def attach_ctbr(env):
    """Install the direct-CTBR step on one archived environment instance."""
    env.step = MethodType(_step_ctbr, env)
    return env


def _euler(rotation):
    """ZYX Euler angles from a body-to-world rotation matrix."""
    roll = torch.atan2(rotation[:, 2, 1], rotation[:, 2, 2])
    pitch = torch.asin((-rotation[:, 2, 0]).clamp(-1, 1))
    yaw = torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])
    return torch.stack((roll, pitch, yaw), dim=1)


class VisualTaskBatch:
    """Rendezvous task with visual actor observations and privileged critic."""

    family = "reach"

    def __init__(self, native, course, experiment, seed):
        self.native = native
        self.course = course
        self.experiment = experiment
        self.task = course.task
        self.moving = self.task == MOVING
        self.fixed = self.task == FIXED
        if not (self.moving or self.fixed):
            raise ValueError("Visual rendezvous supports fixed and moving targets")
        self.family = course.family
        if self.family != "reach":
            raise ValueError("Visual rendezvous requires a reach course")

        cfg = experiment["visual"]
        self.camera = CameraIntrinsics(**cfg["camera"])
        self.history_length = int(cfg.get("history", HISTORY))
        if self.history_length < 1:
            raise ValueError("Detection history must be positive")
        self.target_size_m = float(cfg["target_size_m"])
        self.noise_px = float(cfg.get("noise_px", 0.0))
        self.dropout = float(cfg.get("dropout", 0.0))
        self.maximum_speed = float(experiment["safety"]["max_speed_mps"])
        self.normalize_observations = bool(
            cfg.get("normalize_observations", False)
        )
        self.generator = torch.Generator(device=native.vehicle.pos.device).manual_seed(
            int(seed) + 99173
        )

        self.n = native.plant.n
        self.dt = native.dt
        self.last_action = torch.zeros(
            self.n, ACTION_DIM, device=native.vehicle.pos.device
        )
        self.envelope_stops = torch.zeros_like(native.active)
        self.episode_return = torch.zeros_like(native.arrival_speed)
        self.arrival_time = torch.full_like(native.arrival_speed, float("nan"))
        self.component_returns = {}
        self._last_target_est = None
        self._valid_prev = torch.zeros(self.n, dtype=torch.bool, device=native.vehicle.pos.device)

        self._align_initial_yaw()
        detection, valid = self._detect()
        self.detection = detection
        self.valid = valid
        self.history = detection[:, None, :].repeat(1, self.history_length, 1)
        self.minimum_distance = (
            self.goal_state()[0] - native.vehicle.pos
        ).norm(dim=1)
        self.maximum_speed_seen = native.vehicle.vel.norm(dim=1)
        self.maximum_load_seen = torch.zeros_like(native.arrival_speed)
        self.maximum_tilt_seen = torch.zeros_like(native.arrival_speed)
        self.reward_state = RewardState(
            self, experiment["rewards"], action_mode="ctbr"
        )

    # ------------------------------------------------------------------ target

    def goal_state(self):
        env = self.native
        if self.fixed:
            return (
                env.pos[-1],
                torch.zeros_like(env.vel[0]),
                torch.zeros_like(env.acc[0]),
            )
        return env.pos[env.clock], env.vel[env.clock], env.acc[env.clock]

    @property
    def capture_radius(self):
        return float(
            self.native.settings.get(
                "success_radius_m", self.experiment["dynamic_capture_radius_m"]
            )
        )

    def _align_initial_yaw(self):
        """Point the body-x camera at the initial target azimuth.

        This is an initial-condition choice, not information given to the actor:
        the actor still receives only the resulting detector features.  Without
        a gimbal a forward camera would otherwise start blind for most random
        route headings.
        """
        target = self.goal_state()[0]
        delta = target - self.native.vehicle.pos
        yaw = torch.atan2(delta[:, 1], delta[:, 0])
        c, s = torch.cos(yaw), torch.sin(yaw)
        rot = self.native.vehicle.rot.new_zeros(self.n, 3, 3)
        rot[:, 0, 0] = c
        rot[:, 0, 1] = -s
        rot[:, 1, 0] = s
        rot[:, 1, 1] = c
        rot[:, 2, 2] = 1.0
        self.native.vehicle.rot = rot
        self.native.vehicle.rate.zero_()

    def _detect(self):
        target, _, _ = self.goal_state()
        relative = target - self.native.vehicle.pos
        body = world_to_body(relative, self.native.vehicle.rot)
        return detection_features(
            self.camera,
            body,
            self.target_size_m,
            self.noise_px,
            self.dropout,
            self.generator,
        )

    def _append_detection(self):
        self.detection, self.valid = self._detect()
        self.history = torch.cat(
            (self.history[:, 1:], self.detection[:, None]), dim=1
        )

    # ------------------------------------------------------------- observations

    def _mode(self):
        mode = self.native.vehicle.pos.new_zeros(self.n, 2)
        mode[:, 0] = 1.0 if self.fixed else 0.0
        mode[:, 1] = 1.0 if self.moving else 0.0
        return mode

    def observe(self):
        """Actor observation.  Contains no true target position or velocity."""
        _, velocity = observed_state(self.native)
        rotation = self.native.vehicle.rot
        body_velocity = world_to_body(velocity, rotation)
        euler = _euler(rotation)
        thrust = (self.native.vehicle.thrust / self.native.plant.cfg["physics"]["hover_thrust"])[:, None]
        rate = self.native.vehicle.rate
        if self.normalize_observations:
            body_velocity = body_velocity / 45.0
            rate = rate / 1.2
            euler = euler / math.pi
        remaining = self.native.vehicle.pos.new_full(
            (self.n, 1), (self.native.steps - self.native.clock) * self.dt / 300.0
        )
        age = (
            self.native.delays.clamp_max(self.native.clock)[:, None] * self.dt / 0.2
        )
        radius = self.native.vehicle.pos.new_full(
            (self.n, 1), self.capture_radius / 10.0
        )
        size = self.native.vehicle.pos.new_full(
            (self.n, 1), self.target_size_m / 2.0
        )
        result = torch.cat(
            (
                body_velocity,
                rate,
                thrust,
                euler,
                self.history.flatten(1),
                remaining,
                age,
                self._mode(),
                radius,
                self.last_action,
                size,
            ),
            dim=1,
        )
        if result.shape != (self.n, OBSERVATION_DIM) or not torch.isfinite(result).all():
            raise ValueError("Invalid visual actor observation")
        return result

    def critic_observe(self):
        """Privileged critic observation: true target, wind and plant state."""
        target, target_velocity, _ = self.goal_state()
        velocity = self.native.vehicle.vel
        rotation = self.native.vehicle.rot.reshape(self.n, 9)
        wind = self.native.wind[min(self.native.clock, self.native.steps - 1)]
        drag = self.native.vehicle.drag[:, None]
        tau_rate = self.native.vehicle.tau_rate[:, None]
        tau_thrust = self.native.vehicle.tau_thrust[:, None]
        mass = self.native.vehicle.mass_ratio[:, None]
        position = self.native.vehicle.pos
        target_relative = target - position
        rate = self.native.vehicle.rate
        _, observed_velocity = observed_state(self.native)
        thrust = (
            self.native.vehicle.thrust
            / self.native.plant.cfg["physics"]["hover_thrust"]
        )[:, None]
        if self.normalize_observations:
            target_relative = target_relative / 360.0
            target_velocity = target_velocity / 45.0
            position = position / 1500.0
            velocity = velocity / 45.0
            rate = rate / 1.2
            wind = wind / 10.0
            drag = drag / 0.02
            tau_rate = tau_rate / 0.2
            tau_thrust = tau_thrust / 0.2
            observed_velocity = observed_velocity / 45.0
        remaining = self.native.vehicle.pos.new_full(
            (self.n, 1), (self.native.steps - self.native.clock) * self.dt / 300.0
        )
        radius = self.native.vehicle.pos.new_full(
            (self.n, 1), self.capture_radius / 10.0
        )
        size = self.native.vehicle.pos.new_full(
            (self.n, 1), self.target_size_m / 2.0
        )
        result = torch.cat(
            (
                target_relative,
                target_velocity,
                position,
                velocity,
                rotation,
                rate,
                thrust,
                wind,
                drag,
                tau_rate,
                tau_thrust,
                mass,
                self.last_action,
                remaining,
                self._mode(),
                radius,
                self.detection,
                observed_velocity,
                size,
            ),
            dim=1,
        )
        if result.shape != (self.n, CRITIC_DIM) or not torch.isfinite(result).all():
            raise ValueError("Invalid visual critic observation")
        return result

    # -------------------------------------------------------------- baseline

    def visual_pd(self):
        """Image-space PD baseline using only detector features.

        Bearing plus known target size gives a body-frame range estimate.  The
        baseline never reads the true target state; it is the deployable control
        reference for comparing the learned actor.
        """
        u, v, size, valid = self.history[:, -1].unbind(-1)
        depth = self.target_size_m / size.clamp_min(1e-3)
        body_target = torch.stack(
            (depth, u * depth, v * depth), dim=1
        )
        world_relative = torch.bmm(
            self.native.vehicle.rot, body_target[:, :, None]
        ).squeeze(-1)
        estimate = self.native.vehicle.pos + world_relative

        if self._last_target_est is None:
            forward = self.native.vehicle.rot[:, :, 0]
            self._last_target_est = self.native.vehicle.pos + 100.0 * forward
        valid_any = valid > 0
        target_est = torch.where(
            valid_any[:, None], estimate, self._last_target_est
        )
        # Only differentiate consecutive valid detections; the first valid frame
        # after a dropout must not inject a 100 m / dt "velocity" spike.
        target_velocity = torch.where(
            (valid_any & self._valid_prev)[:, None],
            (estimate - self._last_target_est) / self.dt,
            torch.zeros_like(estimate),
        )
        self._last_target_est = target_est.detach()
        self._valid_prev = valid_any

        position, velocity = observed_state(self.native)
        teacher = self.experiment["teacher"]
        command = (
            target_velocity
            + teacher["kp"] * (target_est - position)
            - teacher["kd"] * (velocity - target_velocity)
        )
        normalized = bounded_action(
            self.native, command / self.native.scale, self.maximum_speed
        )
        return action_to_ctbr(self.native.plant, normalized, self.native.profile)

    # ------------------------------------------------------------------- step

    def step(self, action):
        env = self.native
        if env.clock >= env.steps:
            raise RuntimeError("Cannot step a completed visual rendezvous")
        live = env.active.clone()
        old_position = env.vehicle.pos.clone()
        old_goal = self.goal_state()[0].clone()
        applied = action.clamp(-1, 1)
        if applied.shape != (self.n, ACTION_DIM):
            raise ValueError("Visual rendezvous expects four CTBR channels")
        env.step(applied)

        tilt = torch.rad2deg(
            torch.acos(env.vehicle.rot[:, 2, 2].clamp(-1, 1))
        )
        load = env.vehicle.thrust / env.vehicle.mass_ratio / env.plant.cfg["physics"]["gravity"]
        self.maximum_speed_seen = torch.maximum(
            self.maximum_speed_seen,
            env.vehicle.vel.norm(dim=1).masked_fill(~live, 0),
        )
        self.maximum_load_seen = torch.maximum(
            self.maximum_load_seen, load.masked_fill(~live, 0)
        )
        self.maximum_tilt_seen = torch.maximum(
            self.maximum_tilt_seen, tilt.masked_fill(~live, 0)
        )
        safety = self.experiment["safety"]
        envelope = (
            (env.vehicle.vel.norm(dim=1) > self.maximum_speed)
            | (tilt > safety["hard_tilt_deg"])
            | (load > safety["max_thrust_load_g"])
        )
        self.envelope_stops |= live & envelope
        env.active &= ~envelope
        failed = live & (env.boundary_exits | env.spacing_stops | self.envelope_stops)

        intersects, fraction = segment_hit(
            old_goal - old_position,
            self.goal_state()[0] - env.vehicle.pos,
            self.capture_radius,
        )
        hit = live & ~failed & intersects
        env.arrival_tick[hit] = env.clock
        env.arrival_speed[hit] = env.vehicle.vel[hit].norm(dim=1)
        self.arrival_time[hit] = (env.clock - 1 + fraction[hit]) * env.dt
        env.active &= ~hit

        # A fixed-waypoint native arrival can coincide with a safety failure;
        # keep a finite arrival time for reporting instead of producing NaN.
        native_arrival = env.arrival_tick >= 0
        fallback = env.arrival_tick.to(env.dt.dtype if torch.is_tensor(env.dt) else torch.float32) * env.dt
        self.arrival_time = torch.where(
            native_arrival & ~torch.isfinite(self.arrival_time),
            fallback,
            self.arrival_time,
        )

        distance = (self.goal_state()[0] - env.vehicle.pos).norm(dim=1)
        self.minimum_distance = torch.minimum(
            self.minimum_distance, distance.masked_fill(~live, float("inf"))
        )
        done = live & (~env.active | (env.clock >= env.steps))
        reward, components = self.reward_state.step(
            applied, self.last_action, live, done, failed, hit
        )
        self.last_action = applied
        self.episode_return += reward
        for key, value in components.items():
            if key not in self.component_returns:
                self.component_returns[key] = torch.zeros_like(reward)
            self.component_returns[key] += value
        self._append_detection()
        return reward, done, live, components

    def cases(self):
        env = self.native
        rows = env.cases()
        for slot, row in enumerate(rows):
            arrived = bool(env.arrival_tick[slot] >= 0)
            row["success"] = arrived
            if arrived:
                value = float(self.arrival_time[slot])
                row["arrival_time_s"] = (
                    value
                    if math.isfinite(value)
                    else float(env.arrival_tick[slot]) * env.dt
                )
                row["terminal_speed_mps"] = float(env.arrival_speed[slot])
            else:
                row["arrival_time_s"] = None
                row["terminal_speed_mps"] = None
            row["envelope_stop"] = bool(self.envelope_stops[slot])
            row["success"] = (
                row["success"]
                and not row["envelope_stop"]
                and not row["boundary_exit"]
                and not row["spacing_safety_stop"]
            )
            row["return"] = float(self.episode_return[slot])
            row["minimum_sampled_distance_m"] = float(self.minimum_distance[slot])
            row["maximum_sampled_speed_mps"] = float(self.maximum_speed_seen[slot])
            row["maximum_sampled_thrust_load_g"] = float(self.maximum_load_seen[slot])
            row["maximum_sampled_tilt_deg"] = float(self.maximum_tilt_seen[slot])
            row["reward_components"] = {
                key: float(value[slot]) for key, value in self.component_returns.items()
            }
        return rows
