"""Per-task dense rewards in physical time; ground truth is reward-only information."""

import math

import torch


def distance_potential(distance, settings):
    weight = settings["far_fraction"]
    return weight * torch.exp(-distance / settings["far_scale_m"]) + (
        1 - weight
    ) * torch.exp(-distance / settings["near_scale_m"])


def task_potential(error, family, settings):
    if family == "reach":
        return distance_potential(error, settings)
    return torch.exp(-error / settings["position_scale_m"])


class RewardState:
    def __init__(self, task, configuration, action_mode="velocity"):
        if action_mode not in ("velocity", "ctbr"):
            raise ValueError("Unknown reward action mode")
        self.task = task
        self.action_mode = action_mode
        self.common = configuration["common"]
        self.settings = configuration[task.family]
        self.gamma = math.exp(-task.native.dt / self.settings["discount_time_s"])
        self.lam = math.exp(-task.native.dt / self.settings["advantage_time_s"])
        self.previous_potential = self.potential()

    def potential(self):
        task = self.task
        goal, _, _ = task.goal_state()
        distance = (goal - task.native.vehicle.pos).norm(dim=1)
        return task_potential(distance, task.family, self.settings)

    @torch.no_grad()
    def step(self, action, old_action, live, done, failed, hit):
        task, cfg, common = self.task, self.settings, self.common
        env, dt = task.native, task.native.dt
        goal, velocity, _ = task.goal_state()
        relative = goal - env.vehicle.pos
        distance = relative.norm(dim=1)
        velocity_error = (velocity - env.vehicle.vel).norm(dim=1)
        zero = torch.zeros_like(distance)
        parts = {name: zero.clone() for name in (
            "quality", "position", "velocity", "spacing", "time", "potential",
            "closing", "cpa", "smoothness", "speed_risk", "tilt_risk", "terminal",
        )}
        if task.family == "reach":
            parts["time"] = torch.full_like(distance, -dt * cfg["time_cost"])
            relative_velocity = velocity - env.vehicle.vel
            closing = -(relative * relative_velocity).sum(dim=1) / distance.clamp_min(1e-6)
            parts["closing"] = dt * cfg["closing_weight"] * (
                closing / cfg["closing_scale_mps"]
            ).clamp(-2, 2)
            tcpa = (-(relative * relative_velocity).sum(dim=1) / relative_velocity.square().sum(dim=1).clamp_min(1e-6)).clamp(0, cfg["cpa_horizon_s"])
            dcpa = (relative + tcpa[:, None] * relative_velocity).norm(dim=1)
            parts["cpa"] = -dt * cfg["cpa_weight"] * (dcpa / cfg["far_scale_m"]).clamp(max=2)
            timeout = done & ~hit & ~failed
            parts["terminal"] = cfg["success_bonus"] * hit - cfg["timeout_penalty"] * timeout
        else:
            normalized_position = distance / cfg["position_scale_m"]
            parts["quality"] = dt * cfg["quality_weight"] * torch.exp(-normalized_position.square())
            # Bounded error costs avoid letting a rare large deviation dominate
            # all the fixed-horizon quality benefits.
            parts["position"] = -dt * cfg["position_weight"] * normalized_position.square().clamp(max=cfg["cost_clip"])
            parts["velocity"] = -dt * cfg["velocity_weight"] * (velocity_error / cfg["velocity_scale_mps"]).square().clamp(max=cfg["cost_clip"])
            if task.family == "follow":
                gap = (env.marker[env.clock] - env.vehicle.pos).norm(dim=1)
                low, high = env.settings["spacing_band_m"]
                outside_band = (low - gap).clamp_min(0) + (gap - high).clamp_min(0)
                parts["spacing"] = -dt * cfg["spacing_weight"] * (outside_band / cfg["spacing_scale_m"]).square().clamp(max=cfg["cost_clip"])
                parts["quality"] += dt * cfg["in_band_weight"] * ((gap >= low) & (gap <= high))
        next_potential = self.potential()
        # True success/failure/deadline: absorbing potential is zero. A PPO
        # sampling boundary never enters `done` and retains its bootstrap.
        next_potential = torch.where(done, 0, next_potential)
        parts["potential"] = cfg["potential_weight"] * (self.gamma * next_potential - self.previous_potential)
        self.previous_potential = next_potential
        if self.action_mode == "ctbr":
            # Normalized four-channel CTBR command change.  The physical
            # acceleration implied by a thrust/rate step is plant dependent;
            # this keeps the cost dimensionless and comparable across CTBR axes.
            change = (action - old_action).square().mean(dim=1)
            scale = common.get("ctbr_change_scale", 0.1)
            parts["smoothness"] = -dt * common["smoothness_weight"] * (
                change / scale
            ).square().clamp(max=common["smoothness_clip"])
        else:
            delta_velocity = (action - old_action) * env.scale
            command_acceleration = delta_velocity / dt
            parts["smoothness"] = -dt * common["smoothness_weight"] * (
                command_acceleration.norm(dim=1) / common["command_acceleration_scale_mps2"]
            ).square().clamp(max=common["smoothness_clip"])
        speed = env.vehicle.vel.norm(dim=1)
        soft_speed = common["soft_speed_fraction"] * task.maximum_speed
        parts["speed_risk"] = -dt * common["speed_risk_weight"] * (
            (speed - soft_speed).clamp_min(0) / (task.maximum_speed - soft_speed)
        ).square().clamp(max=1)
        tilt = torch.rad2deg(torch.acos(env.vehicle.rot[:, 2, 2].clamp(-1, 1)))
        soft_tilt = common["soft_tilt_deg"]
        parts["tilt_risk"] = -dt * common["tilt_risk_weight"] * (
            (tilt - soft_tilt).clamp_min(0) / (env.profile["tilt_limit_deg"] - soft_tilt)
        ).square().clamp(max=1)
        # Fixed-horizon tasks must not gain by terminating early to avoid the
        # remaining error costs. Charge a conservative remaining-time cost, but
        # cap the remaining horizon so one early failure cannot dominate the
        # value target for long-horizon courses. The cap is optional so the
        # original reward remains unchanged for older configs.
        remaining_s = env.vehicle.pos.new_full(
            (env.vehicle.pos.shape[0],), float((env.steps - env.clock) * dt)
        )
        cap = common.get("failure_remaining_cap_s")
        if cap is not None:
            remaining_s = remaining_s.clamp(max=float(cap))
        failure_cost = common["failure_penalty"] + common["failure_remaining_cost_per_s"] * remaining_s
        parts["terminal"] -= failure_cost * failed
        parts = {key: torch.where(live, value, 0) for key, value in parts.items()}
        reward = sum(parts.values()) * common.get("reward_scale", 1.0)
        if not torch.isfinite(reward).all():
            raise FloatingPointError("Nonfinite task reward")
        return reward, parts
