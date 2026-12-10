"""Adapt the archived 59-course simulator without changing its native task scores."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from pursuit_rl.config.rescue import DEFAULTS
from pursuit_rl.curriculum.controllers import bounded_action, observed_state
from pursuit_rl.curriculum.rewards import RewardState
from pursuit_rl.simulation.torch_backend import segment_hit


FAMILIES = ("follow", "reach", "track")
TASK_FAMILIES = {
    "cooperative_following": "follow",
    "fixed_rendezvous": "reach",
    "time_indexed_route_tracking": "track",
    "moving_rendezvous": "reach",
}
OBSERVATION_DIM = 48
SCHEMA = "task-conditioned-dagger-ppo-v1"


def merge(base, overlay):
    result = deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_experiment(path, seen=()):
    path = Path(path).resolve()
    if path in seen:
        raise ValueError("Experiment inheritance cycle")
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Experiment must be a mapping")
    parent = value.pop("extends", None)
    return merge(load_experiment(path.parent / parent, (*seen, path)), value) if parent else value


def configuration_hash(experiment, curriculum):
    return sha256(json.dumps({"experiment": experiment, "curriculum": curriculum}, sort_keys=True, allow_nan=False).encode()).hexdigest()


def validate_experiment(experiment, curriculum):
    if experiment.get("schema") != SCHEMA or curriculum.get("schema") != "cooperative-flight-curriculum-v1":
        raise ValueError("Unsupported experiment/curriculum schema")
    course_filter = experiment.get("course_filter", [])
    if not isinstance(course_filter, list) or set(course_filter) - set(TASK_FAMILIES):
        raise ValueError("course_filter must be a list of known tasks")
    visual = experiment.get("visual")
    if visual is not None:
        if not isinstance(visual, dict):
            raise ValueError("visual must be a mapping")
        camera = visual.get("camera")
        if not isinstance(camera, dict) or not {"width", "height", "fx", "fy", "cx", "cy"} <= set(camera):
            raise ValueError("visual.camera must define width/height/fx/fy/cx/cy")
        if not (isinstance(camera["width"], int) and camera["width"] > 0
                and isinstance(camera["height"], int) and camera["height"] > 0
                and all(type(camera[k]) in (int, float) and math.isfinite(camera[k]) for k in ("fx", "fy", "cx", "cy"))
                and camera["fx"] > 0 and camera["fy"] > 0):
            raise ValueError("Invalid visual camera intrinsics")
        if type(visual.get("history", 3)) is not int or visual.get("history", 3) < 1:
            raise ValueError("visual.history must be a positive integer")
        if not (type(visual.get("target_size_m")) in (int, float) and math.isfinite(visual["target_size_m"]) and visual["target_size_m"] > 0):
            raise ValueError("visual.target_size_m must be finite and positive")
        if not (0 <= float(visual.get("noise_px", 0.0)) < math.inf and 0 <= float(visual.get("dropout", 0.0)) <= 1):
            raise ValueError("Invalid visual detector noise/dropout")
    if set(experiment["rewards"]) != {"common", *FAMILIES}:
        raise ValueError("Exactly three reward families and common costs are required")
    def check_finite(value):
        if isinstance(value, dict):
            for child in value.values():
                check_finite(child)
        elif isinstance(value, list):
            for child in value:
                check_finite(child)
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Configuration contains a nonfinite number")
    check_finite(experiment)
    for settings in experiment["rewards"].values():
        if any(type(value) not in (int, float) or value < 0 for value in settings.values()):
            raise ValueError("Reward settings must be finite nonnegative numbers")
    for family in FAMILIES:
        settings = experiment["rewards"][family]
        if settings["discount_time_s"] <= 0 or settings["advantage_time_s"] <= 0:
            raise ValueError("Reward time scales must be positive")
    if experiment["teacher"]["tracking_method"] not in ("route_pd", "aligned_route_pd") or experiment["teacher"]["reach_method"] != "goal_pd":
        raise ValueError("Teachers must respect the declared task objective")
    if not isinstance(experiment["teacher"]["privileged"], bool):
        raise ValueError("Teacher privilege must be explicit")
    if "visual" in experiment["teacher"] and not isinstance(experiment["teacher"]["visual"], bool):
        raise ValueError("teacher.visual must be boolean")
    if set(experiment["baselines"]["methods"]) - {"route_pd", "aligned_route_pd", "goal_pd", "visual_pd"}:
        raise ValueError("Unknown or privileged evaluation baseline")
    if len(experiment["baselines"]["methods"]) != len(set(experiment["baselines"]["methods"])):
        raise ValueError("Duplicate evaluation baseline")
    if experiment["training"]["on_retention_regression"] != "warn":
        raise ValueError("This version records old-course regression as a warning")
    if experiment["training"]["on_unpassed_level"] != "stop":
        raise ValueError("Current-course gate failure must stop advancement")
    for key in ("parallel_envs", "retention_envs", "max_rounds_per_level", "check_every_rounds",
                "label_stride", "max_labels_per_rollout", "replay_capacity_per_course",
                "imitation_updates", "minimum_imitation_updates", "imitation_batch_size", "rollout_steps"):
        value = experiment["training"][key]
        if type(value) is not int or value < 1:
            raise ValueError(f"Training count must be a positive integer: {key}")
    for key in ("teacher_mix_decay", "teacher_mix_min", "current_replay_fraction", "imitation_update_decay"):
        if not 0 <= experiment["training"][key] <= 1:
            raise ValueError(f"Training fraction is outside [0,1]: {key}")
    if not 0 < experiment["rewards"]["common"]["soft_speed_fraction"] < 1:
        raise ValueError("Soft speed fraction must lie inside (0,1)")
    if not 0 < experiment["rewards"]["common"]["soft_tilt_deg"] < curriculum["simulation"]["controller_tilt_limit_deg"]:
        raise ValueError("Soft tilt threshold must be below the commanded tilt limit")
    if not 0 <= experiment["rewards"]["reach"]["far_fraction"] <= 1:
        raise ValueError("Far potential fraction is outside [0,1]")
    for family, keys in {"common": ("command_acceleration_scale_mps2",),
                         "follow": ("position_scale_m", "velocity_scale_mps", "spacing_scale_m"),
                         "reach": ("far_scale_m", "near_scale_m", "closing_scale_mps"),
                         "track": ("position_scale_m", "velocity_scale_mps")}.items():
        if any(experiment["rewards"][family][key] <= 0 for key in keys):
            raise ValueError("Reward normalization scales must be positive")
    split_sets = [set(experiment["evaluation"][name]["seeds"]) for name in ("development", "holdout")]
    if split_sets[0] & split_sets[1]:
        raise ValueError("Development and holdout seeds overlap")
    for split in ("development", "holdout"):
        section = experiment["evaluation"][split]
        if len(section["seeds"]) != len(set(section["seeds"])) or section["episodes_per_seed"] < 1:
            raise ValueError("Invalid evaluation split")
    if any(seed >= 10_000_000 or seed < 0 for seeds in split_sets for seed in seeds):
        raise ValueError("Evaluation seeds must be below the reserved training-seed domain")
    if experiment["training"]["mode"] not in ("dagger_ppo", "dagger_only", "bc_only"):
        raise ValueError("Unknown training mode")
    if not 0 < experiment["evaluation"]["minimum_success_rate"] <= 1:
        raise ValueError("Invalid success threshold")
    if curriculum["simulation"]["policy_step_s"] <= 0:
        raise ValueError("Invalid policy period")


@dataclass
class Course:
    index: int
    name: str
    task: str
    stage: dict
    level: dict
    initial_separation_m: list | None = None

    @property
    def family(self):
        return TASK_FAMILIES[self.task]


class CourseFactory:
    def __init__(self, native_api, experiment, curriculum, device="cpu"):
        validate_experiment(experiment, curriculum)
        self.api, self.experiment, self.plan = native_api, experiment, curriculum
        self.visual = bool(experiment.get("visual"))
        self.device = torch.device(device)
        self.cfg = native_api.fixed.load_config()
        self.profile = merge(DEFAULTS, experiment["physical_profile"])
        self.profile["tilt_limit_deg"] = curriculum["simulation"]["controller_tilt_limit_deg"]
        if not self.profile["tilt_limit_deg"] <= experiment["safety"]["hard_tilt_deg"] <= self.cfg["physics"]["max_tilt_deg"]:
            raise ValueError("Command, hard and physical tilt bounds are inconsistent")
        if min(experiment["safety"]["max_speed_mps"], experiment["safety"]["max_thrust_load_g"], experiment["dynamic_capture_radius_m"]) <= 0:
            raise ValueError("Safety bounds and capture radius must be positive")
        self.courses = []
        for stage in curriculum["stages"]:
            for level in stage["levels"]:
                task = level.get("task", stage["task"])
                if task not in TASK_FAMILIES:
                    raise ValueError(f"Unknown task: {task}")
                self.courses.append(Course(len(self.courses), level["id"], task, stage, level))
        native = {course.name: course for course in self.courses}
        for addition in experiment.get("additional_courses", []):
            source = native[addition["reference_level"]]
            if source.family != "track" or addition["task"] != "moving_rendezvous":
                raise ValueError("Dynamic rendezvous must reuse a moving reference course")
            stage = deepcopy(source.stage)
            if "horizon_s" in addition:
                stage["moving_reference_profiles"][source.level["reference_profile"]]["horizon_s"] = addition["horizon_s"]
            self.courses.append(Course(len(self.courses), addition["id"], addition["task"], stage, source.level, addition["initial_separation_m"]))
        if len({course.name for course in self.courses}) != len(self.courses):
            raise ValueError("Duplicate course identifiers")
        filter_tasks = set(experiment.get("course_filter", []))
        if filter_tasks:
            self.courses = [course for course in self.courses if course.task in filter_tasks]
            for index, course in enumerate(self.courses):
                course.index = index
        if not self.courses:
            raise ValueError("course_filter selected no courses")

    def make(self, index, count, seed, holdout=False):
        course = self.courses[index]
        profile = deepcopy(self.profile)
        reference = course.level.get("reference_profile")
        if reference:
            scale = course.stage["moving_reference_profiles"][reference].get("horizontal_velocity_scale_mps")
            if scale:
                profile["velocity_scale"] = [scale, scale, profile["velocity_scale"][2]]
        native = self.api.CourseBatch(self.cfg, profile, self.plan, course.stage, course.level, count, seed, holdout)
        if course.initial_separation_m:
            self._separate(native, course.initial_separation_m, seed)
        move_native(native, self.device, seed)
        if self.visual:
            from pursuit_rl.curriculum.visual_rendezvous import VisualTaskBatch, attach_ctbr
            attach_ctbr(native)
            return VisualTaskBatch(native, course, self.experiment, seed)
        return TaskBatch(native, course, self.experiment)

    def _separate(self, env, bounds, seed):
        rng = torch.Generator().manual_seed(seed + 19291)
        direction = env.pos[min(round(1 / env.dt), env.steps)] - env.pos[0]
        direction[:, 2] = 0
        direction = F.normalize(direction, dim=1)
        distance = bounds[0] + (bounds[1] - bounds[0]) * torch.rand(env.n, generator=rng)
        start = env.pos[0] - distance[:, None] * direction
        margin = self.plan["simulation"]["planned_route_edge_margin_m"]
        low = torch.minimum(env.pos[..., :2].amin(dim=0), start[:, :2])
        high = torch.maximum(env.pos[..., :2].amax(dim=0), start[:, :2])
        available = 2 * (env.boundary - margin)
        if ((high - low) > available).any():
            raise ValueError("Dynamic capture route plus approach does not fit the scene")
        shift = (-env.boundary + margin - low).clamp_min(0) + (env.boundary - margin - high).clamp_max(0)
        env.pos[..., :2] += shift
        start[:, :2] += shift
        env.vehicle.pos = start
        env.errors.clear()
        env.readings[:] = torch.cat((env.vehicle.pos, env.vehicle.vel), dim=1)
        env.update_observation()


def move_native(env, device, seed):
    """Generate paired scenarios on CPU, then keep simulation and learning on device."""
    def move_fields(obj):
        for key, value in vars(obj).items():
            if isinstance(value, torch.Tensor):
                setattr(obj, key, value.to(device))
            elif isinstance(value, list) and value and isinstance(value[0], torch.Tensor):
                setattr(obj, key, [item.to(device) for item in value])
    move_fields(env)
    move_fields(env.plant)
    move_fields(env.plant.u)
    move_fields(env.plant.t)
    env.plant.device = device
    env.plant.gen = torch.Generator(device=device).manual_seed(seed)
    env.vehicle = env.plant.u


class TaskBatch:
    def __init__(self, native, course, experiment):
        self.native, self.course, self.experiment = native, course, experiment
        self.family, self.dynamic = course.family, course.task == "moving_rendezvous"
        self.maximum_speed = experiment["safety"]["max_speed_mps"]
        self.last_action = torch.zeros(native.n, 3, device=native.vehicle.pos.device)
        self.envelope_stops = torch.zeros_like(native.active)
        self.episode_return = torch.zeros_like(native.arrival_speed)
        self.arrival_time = torch.full_like(native.arrival_speed, float("nan"))
        self.minimum_distance = (self.goal_state()[0] - native.vehicle.pos).norm(dim=1)
        self.maximum_speed_seen = native.vehicle.vel.norm(dim=1)
        self.maximum_load_seen = torch.zeros_like(native.arrival_speed)
        self.maximum_tilt_seen = torch.zeros_like(native.arrival_speed)
        self.component_returns = {}
        self.reward_state = RewardState(self, experiment["rewards"])

    def goal_state(self):
        env = self.native
        if self.course.task == "fixed_rendezvous":
            return env.pos[-1], torch.zeros_like(env.vel[0]), torch.zeros_like(env.acc[0])
        return env.pos[env.clock], env.vel[env.clock], env.acc[env.clock]

    def observe(self):
        env = self.native
        position, _ = observed_state(env)
        goal, velocity, _ = self.goal_state()
        base = env.observation
        scale_context = (env.scale / base.new_tensor([4., 4., 2.])).log2().expand(env.n, -1)
        mode = base.new_zeros(env.n, 3)
        mode[:, FAMILIES.index(self.family)] = 1
        # Only the current announced reference/target is exposed. The final
        # point is read exclusively for a known, stationary waypoint task.
        goal_relative = torch.asinh((goal - position) / 30)
        marker_relative = (env.marker[env.clock] - position) / 10 if env.marker is not None else torch.zeros_like(position)
        radius = self.capture_radius
        extra = base.new_tensor([
            radius / 10, env.settings.get("nominal_spacing_m", 0) / 10,
            env.score.get("position_error_tolerance_m", 1) / 2,
        ]).expand(env.n, -1)
        remaining = base.new_full((env.n, 1), (env.steps - env.clock) * env.dt / 300)
        age = env.delays.clamp_max(env.clock)[:, None] * env.dt / .2
        result = torch.cat((base, scale_context, mode, goal_relative, velocity / 30,
                            marker_relative, extra, remaining, age, self.last_action), dim=1)
        if result.shape[-1] != OBSERVATION_DIM or not torch.isfinite(result).all():
            raise ValueError("Invalid task-conditioned observation")
        return result

    @property
    def capture_radius(self):
        if self.family != "reach":
            return 0.0
        return self.native.settings.get("success_radius_m", self.experiment["dynamic_capture_radius_m"])

    def step(self, action):
        env = self.native
        if env.clock >= env.steps:
            raise RuntimeError("Cannot step a completed course")
        live = env.active.clone()
        old_position = env.vehicle.pos.clone()
        old_goal = self.goal_state()[0].clone()
        applied = bounded_action(env, action, self.maximum_speed)
        env.step(applied)
        safety = self.experiment["safety"]
        tilt = torch.rad2deg(torch.acos(env.vehicle.rot[:, 2, 2].clamp(-1, 1)))
        load = env.vehicle.thrust / env.vehicle.mass_ratio / env.plant.cfg["physics"]["gravity"]
        self.maximum_speed_seen = torch.maximum(self.maximum_speed_seen, env.vehicle.vel.norm(dim=1).masked_fill(~live, 0))
        self.maximum_load_seen = torch.maximum(self.maximum_load_seen, load.masked_fill(~live, 0))
        self.maximum_tilt_seen = torch.maximum(self.maximum_tilt_seen, tilt.masked_fill(~live, 0))
        envelope = (env.vehicle.vel.norm(dim=1) > self.maximum_speed) | (tilt > safety["hard_tilt_deg"]) | (load > safety["max_thrust_load_g"])
        self.envelope_stops |= live & envelope
        env.active &= ~envelope
        failed = live & (env.boundary_exits | env.spacing_stops | self.envelope_stops)
        hit = torch.zeros_like(live)
        if self.family == "reach":
            # Prevent tunnelling at high relative speed. The original stationary
            # courses use a policy-tick entry test; this adds segment detection
            # with the same physical radius and deadline.
            intersects, fraction = segment_hit(old_goal - old_position, self.goal_state()[0] - env.vehicle.pos, self.capture_radius)
            hit = live & ~failed & intersects
            env.arrival_tick[hit] = env.clock
            env.arrival_speed[hit] = env.vehicle.vel[hit].norm(dim=1)
            self.arrival_time[hit] = (env.clock - 1 + fraction[hit]) * env.dt
            env.active &= ~hit
        distance = (self.goal_state()[0] - env.vehicle.pos).norm(dim=1)
        self.minimum_distance = torch.minimum(self.minimum_distance, distance.masked_fill(~live, float("inf")))
        done = live & (~env.active | (env.clock >= env.steps))
        reward, components = self.reward_state.step(applied, self.last_action, live, done, failed, hit)
        self.last_action = applied
        self.episode_return += reward
        for key, value in components.items():
            if key not in self.component_returns:
                self.component_returns[key] = torch.zeros_like(reward)
            self.component_returns[key] += value
        return reward, done, live, components

    def cases(self):
        env = self.native
        rows = env.cases()
        for slot, row in enumerate(rows):
            if self.family == "reach":
                row["success"] = bool(env.arrival_tick[slot] >= 0)
                row["arrival_time_s"] = float(self.arrival_time[slot]) if env.arrival_tick[slot] >= 0 else None
                row["terminal_speed_mps"] = float(env.arrival_speed[slot]) if env.arrival_tick[slot] >= 0 else None
            row["envelope_stop"] = bool(self.envelope_stops[slot])
            row["success"] = row["success"] and not row["envelope_stop"] and not row["boundary_exit"] and not row["spacing_safety_stop"]
            row["return"] = float(self.episode_return[slot])
            row["minimum_sampled_distance_m"] = float(self.minimum_distance[slot])
            row["maximum_sampled_speed_mps"] = float(self.maximum_speed_seen[slot])
            row["maximum_sampled_thrust_load_g"] = float(self.maximum_load_seen[slot])
            row["maximum_sampled_tilt_deg"] = float(self.maximum_tilt_seen[slot])
            row["reward_components"] = {key: float(value[slot]) for key, value in self.component_returns.items()}
        return rows
