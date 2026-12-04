"""Explicit PD roles. Only a training teacher may access privileged disturbances."""

from dataclasses import asdict, dataclass
import math

import torch

from pursuit_rl.simulation.rescue_control import limit_norm


def observed_state(env):
    """Native delayed measurement, with no access to the true vehicle state."""
    reading = env.readings[(env.clock - env.delays) % len(env.readings), env.slots]
    return reading[:, :3], reading[:, 3:]


def bounded_action(env, action, maximum_speed):
    velocity = limit_norm(action.clamp(-1, 1) * env.scale, maximum_speed)
    return (velocity / env.scale).clamp(-1, 1)


@dataclass(frozen=True)
class PDRole:
    role: str
    method: str
    kp: float = 1.15
    kd: float = 1.85
    privileged: bool = False
    maximum_speed_mps: float = 45.0

    def __post_init__(self):
        if self.role not in ("teacher", "baseline"):
            raise ValueError("PD role must be teacher or baseline")
        if self.method not in ("route_pd", "goal_pd", "aligned_route_pd"):
            raise ValueError("Unknown PD method")
        if self.privileged and self.role != "teacher":
            raise ValueError("Privileged PD is restricted to training teachers")
        if any(not math.isfinite(value) or value <= 0 for value in (self.kp, self.kd, self.maximum_speed_mps)):
            raise ValueError("PD gains and speed bound must be positive")


class PDController:
    def __init__(self, specification):
        self.specification = specification

    @property
    def identity(self):
        return asdict(self.specification)

    @torch.no_grad()
    def __call__(self, task):
        env, spec = task.native, self.specification
        position, velocity = observed_state(env)
        if spec.method == "aligned_route_pd":
            age = env.delays.clamp_max(env.clock)[:, None] * env.dt
            position = position + velocity * age
        if spec.method == "goal_pd":
            if task.family != "reach":
                raise ValueError("goal_pd is only defined for rendezvous tasks")
            goal, reference_velocity, reference_acceleration = task.goal_state()
        else:
            goal = env.pos[env.clock]
            reference_velocity = env.vel[env.clock]
            reference_acceleration = env.acc[env.clock]
        acceleration = (
            reference_acceleration
            + spec.kp * (goal - position)
            + spec.kd * (reference_velocity - velocity)
        )
        if spec.privileged:
            # This is the only PD path that reads simulated wind and drag.
            wind = env.wind[min(env.clock, env.steps - 1)]
            apparent = velocity - wind
            actual_drag = env.vehicle.drag[:, None] * apparent * apparent.norm(dim=1, keepdim=True)
            nominal_drag = env.plant.cfg["physics"]["drag"] * velocity * velocity.norm(dim=1, keepdim=True)
            acceleration = acceleration + actual_drag - nominal_drag
        command = velocity + acceleration / env.profile["velocity_gain"]
        return bounded_action(env, command / env.scale, spec.maximum_speed_mps)


def teacher_for(task, configuration):
    method = configuration["reach_method"] if task.family == "reach" else configuration["tracking_method"]
    return PDController(PDRole(
        role="teacher", method=method, kp=configuration["kp"], kd=configuration["kd"],
        privileged=configuration["privileged"], maximum_speed_mps=task.maximum_speed,
    ))


def baseline_for(task, name, configuration):
    if name not in configuration["methods"]:
        raise ValueError("Baseline was not declared in the experiment")
    return PDController(PDRole(
        role="baseline", method=name, kp=configuration["kp"], kd=configuration["kd"],
        privileged=False, maximum_speed_mps=task.maximum_speed,
    ))
