"""Replay clock-study failures and test route-tracking changes on new seeds."""

import argparse
import math
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from continue_cooperative_v2 import digest, read_json, write_json
from run_cooperative_clock_reliability import (
    CONFIG,
    EXPERIMENT as CLOCK_EXPERIMENT,
    REPO,
    ReliabilityController,
    ReliabilityRoutes,
    load_plan,
    prepare_runner,
)
from run_cooperative_speed_transfer import score


EXPERIMENT = REPO / "configs/cooperative_ablations/11_tracking_replay.json"
CANDIDATES = (
    "innovation_gate_pd",
    "reference_preview_pd",
    "integral_pd",
    "preview_integral_pd",
)


class TrackingController(ReliabilityController):
    def __init__(self, name, fixed, timing, settings):
        super().__init__("innovation_gate_pd", fixed, timing)
        self.name = name
        self.control = settings

    def reference_acceleration(self, env):
        if env.clock == 0:
            ticks = torch.arange(env.steps + 1)
            width = max(
                1, round(self.control["reference_average_half_width_s"] / env.dt)
            )
            center = ticks + round(self.control["preview_s"] / env.dt)
            left = (center - width).clamp(0, env.steps - 1)
            right = (center + width).clamp(1, env.steps)
            self.reference_feedforward = (env.vel[right] - env.vel[left]) / (
                (right - left) * env.dt
            )[:, None, None]
        return self.reference_feedforward[env.clock]

    def disturbance_feedforward(self, env, age, velocity, gain):
        """Estimate a persistent horizontal disturbance from past commands and readings."""
        settings = self.control["observer"]
        sample_tick = env.clock - (age[:, 0] / env.dt).round().long()
        sample_tick = sample_tick.clamp(0, env.clock)
        if env.clock == 0:
            self.command_history = velocity.new_zeros(env.steps + 1, env.n, 2)
            self.previous_sample_tick = sample_tick
            self.previous_sample_velocity = velocity[:, :2]
            self.disturbance_coefficient = velocity.new_zeros(env.n)
        speed = velocity[:, :2].norm(dim=1)
        tangent = velocity[:, :2] / speed.clamp_min(1e-8)[:, None]
        interval = (sample_tick - self.previous_sample_tick) * env.dt
        reference_window = max(1, round(settings["sample_interval_s"] / env.dt))
        start = max(0, env.clock - reference_window)
        planned_change = (env.vel[env.clock, :, :2] - env.vel[start, :, :2]).norm(
            dim=1
        ) / max(env.dt, (env.clock - start) * env.dt)
        past_cmd = self.command_history[(sample_tick - 1).clamp_min(0), env.slots]
        previous_cmd = self.command_history[
            (self.previous_sample_tick - 1).clamp_min(0), env.slots
        ]
        sample_velocity = velocity[:, :2]
        mean_velocity = 0.5 * (sample_velocity + self.previous_sample_velocity)
        mean_cmd = 0.5 * (past_cmd + previous_cmd)
        acceleration = (
            sample_velocity - self.previous_sample_velocity
        ) / interval.clamp_min(env.dt)[:, None]
        residual = ((gain * (mean_cmd - mean_velocity) - acceleration) * tangent).sum(
            dim=1
        )
        limit = settings["coefficient_limit"]
        estimate = (residual / speed.square().clamp_min(1.0)).clamp(-limit, limit)
        fresh = interval >= settings["sample_interval_s"] - 0.5 * env.dt
        usable = (
            fresh
            & (interval <= settings["maximum_sample_interval_s"])
            & (env.clock * env.dt >= settings["start_s"])
            & (speed >= settings["minimum_speed_mps"])
            & (planned_change <= settings["maximum_reference_acceleration_mps2"])
            & (
                acceleration.norm(dim=1)
                <= settings["maximum_measured_acceleration_mps2"]
            )
            & env.active
        )
        alpha = 1 - (-interval.clamp_min(0) / settings["time_constant_s"]).exp()
        next_coefficient = torch.lerp(self.disturbance_coefficient, estimate, alpha)
        self.disturbance_coefficient = torch.where(
            usable, next_coefficient, self.disturbance_coefficient
        )
        self.previous_sample_tick = torch.where(
            fresh, sample_tick, self.previous_sample_tick
        )
        self.previous_sample_velocity = torch.where(
            fresh[:, None], sample_velocity, self.previous_sample_velocity
        )
        correction = (self.disturbance_coefficient * speed.square()).clamp(
            -settings["acceleration_limit_mps2"], settings["acceleration_limit_mps2"]
        )
        return torch.nn.functional.pad(correction[:, None] * tangent, (0, 1))

    def set_nominal_cruise_trim(self, env):
        """Counterfactual reset for a cruise-entry scenario, using nominal parameters."""
        physics = env.plant.cfg["physics"]
        velocity = env.vel[0]
        forward_force = (
            physics["drag"] * velocity[:, :2] * velocity.norm(dim=1, keepdim=True)
        )
        force_limit = physics["gravity"] * math.tan(
            math.radians(env.profile["tilt_limit_deg"])
        )
        forward_force = forward_force * (
            force_limit / forward_force.norm(dim=1, keepdim=True).clamp_min(1e-8)
        ).clamp_max(1.0)
        force = torch.nn.functional.pad(
            forward_force, (0, 1), value=-physics["gravity"]
        )
        magnitude = force.norm(dim=1)
        body_z = -force / magnitude[:, None]
        heading = env.vehicle.rot[:, :, 0].clone()
        heading[:, 2] = 0.0
        body_y = torch.linalg.cross(body_z, heading, dim=1)
        body_y = torch.nn.functional.normalize(body_y, dim=1)
        body_x = torch.linalg.cross(body_y, body_z, dim=1)
        env.vehicle.rot = torch.stack((body_x, body_y, body_z), dim=2)
        env.vehicle.thrust = magnitude.clamp(
            physics["thrust_min"], physics["thrust_max"]
        )

    def __call__(self, env):
        if self.name == "trim_reset_diagnostic_pd" and env.clock == 0:
            self.set_nominal_cruise_trim(env)
        age = self.age(env)[:, None]
        position_error = env.observation[:, :3] * 2
        velocity_error = env.observation[:, 3:6] * 2
        velocity = env.vel[env.clock] - velocity_error
        position_error = position_error - age * velocity
        reference_acceleration = (
            self.reference_acceleration(env)
            if self.name in ("reference_preview_pd", "preview_integral_pd")
            else env.acc[env.clock]
        )
        desired = (
            reference_acceleration
            + self.fixed.KP * position_error
            + self.fixed.KD * velocity_error
        )
        gain = env.profile["velocity_gain"]
        if self.name == "startup_integral_pd":
            startup = self.control["startup"]
            remaining = max(0.0, 1 - env.clock * env.dt / startup["duration_s"])
            direction = torch.nn.functional.normalize(env.vel[env.clock, :, :2], dim=1)
            along_correction = (
                (
                    startup["extra_kp"] * position_error[:, :2]
                    + startup["extra_kd"] * velocity_error[:, :2]
                )
                * direction
            ).sum(dim=1)
            limit = startup["acceleration_limit_mps2"]
            along_correction = remaining * along_correction.clamp(-limit, limit)
            desired = desired + torch.nn.functional.pad(
                along_correction[:, None] * direction, (0, 1)
            )
        if self.name in ("integral_pd", "preview_integral_pd", "startup_integral_pd"):
            if env.clock == 0:
                self.integral = torch.zeros_like(position_error)
            increment = position_error * (env.dt * self.control["integral_gain"])
            proposal = self.integral + increment
            bound = self.control["integral_acceleration_limit_mps2"]
            proposal = proposal * (
                bound / proposal.norm(dim=1, keepdim=True).clamp_min(1e-8)
            ).clamp_max(1.0)
            requested = (velocity + (desired + proposal) / gain) / env.scale
            updating = env.active & (requested.abs().amax(dim=1) < 0.99)
            self.integral = torch.where(updating[:, None], proposal, self.integral)
            desired = desired + self.integral
        if self.name == "sim_drag_diagnostic_pd":
            nominal = env.plant.cfg["physics"]["drag"]
            drag_mismatch = (env.vehicle.drag - nominal)[:, None]
            desired = desired + drag_mismatch * velocity * velocity.norm(
                dim=1, keepdim=True
            )
        if self.name == "disturbance_observer_pd":
            desired = desired + self.disturbance_feedforward(env, age, velocity, gain)
        action = ((velocity + desired / gain) / env.scale).clamp(-0.99, 0.99)
        if self.name == "disturbance_observer_pd":
            self.command_history[env.clock] = (action * env.scale)[:, :2]
        return action


class Trace:
    CHANNELS = (
        "position_along_m",
        "position_lateral_m",
        "position_vertical_m",
        "velocity_error_along_mps",
        "command_along_mps",
        "aircraft_along_mps",
        "actual_acceleration_along_mps2",
        "age_estimate_error_ms",
    )

    def __init__(self, control, slots, every_s):
        self.control = control
        self.slots = slots
        self.every_s = every_s
        self.rows = []

    def __call__(self, env):
        command = self.control(env)
        stride = max(1, round(self.every_s / env.dt))
        if env.clock % stride == 0 or not self.rows:
            tangent = env.vel[env.clock, :, :2]
            tangent = tangent / tangent.norm(dim=1, keepdim=True).clamp_min(1e-8)
            normal = torch.stack((-tangent[:, 1], tangent[:, 0]), dim=1)
            error = env.pos[env.clock] - env.vehicle.pos
            velocity_error = env.vel[env.clock] - env.vehicle.vel
            desired = command * env.scale
            velocity = env.vehicle.vel.clone()
            actual_acceleration = (
                torch.zeros_like(velocity)
                if env.clock == 0
                else (velocity - self.previous_velocity) / env.dt
            )
            age_error_ms = (self.control.age(env) - env.delays * env.dt) * 1000
            samples = torch.stack(
                (
                    (error[:, :2] * tangent).sum(1),
                    (error[:, :2] * normal).sum(1),
                    error[:, 2],
                    (velocity_error[:, :2] * tangent).sum(1),
                    (desired[:, :2] * tangent).sum(1),
                    (velocity[:, :2] * tangent).sum(1),
                    (actual_acceleration[:, :2] * tangent).sum(1),
                    age_error_ms,
                ),
                dim=1,
            )
            self.rows.append(
                {
                    "time_s": round(env.clock * env.dt, 4),
                    "values": samples[self.slots].tolist(),
                }
            )
        self.previous_velocity = env.vehicle.vel.clone()
        return command


def controller(name, routes, settings):
    fixed = routes.api.fixed
    timing = routes.calibration["prediction"]
    if name in ("innovation_gate_pd", "oracle_pd"):
        return ReliabilityController(name, fixed, timing)
    return TrackingController(name, fixed, timing, settings)


def replay_inputs(args, plan):
    launch = read_json(args.previous_launch)
    if launch["split"] != "extended" or launch["smoke"]:
        raise ValueError("Replay requires the previous full extended evaluation")
    expected = {
        "experiment_sha256": digest(CLOCK_EXPERIMENT),
        "curriculum_sha256": digest(args.config),
        "source_sha256": digest(args.source),
    }
    if any(launch[key] != value for key, value in expected.items()):
        raise ValueError("Replay files do not match this simulator's experiment inputs")
    if (
        launch["case_seeds"] != plan["evaluation"]["seeds"]
        or launch["cases"] != plan["evaluation"]["cases"]
    ):
        raise ValueError("Replay scenario definitions differ from the previous run")
    entry = read_json(args.previous_comparison)[args.case]["methods"]
    original = {
        name: {(r["seed"], r["slot"]): r for r in entry[name]["episodes"]}
        for name in ("innovation_gate_pd", "oracle_pd")
    }
    if original["innovation_gate_pd"].keys() != original["oracle_pd"].keys():
        raise ValueError("Previous single-link and true-age episode IDs do not match")
    return original


def comparison(rows, baseline):
    first = {(r["seed"], r["slot"]): r for r in rows}
    second = {(r["seed"], r["slot"]): r for r in baseline}
    if (
        len(first) != len(rows)
        or len(second) != len(baseline)
        or first.keys() != second.keys()
    ):
        raise ValueError("Unpaired episodes")
    pairs = [(row, second[key]) for key, row in first.items()]
    if not pairs:
        return {}
    return {
        "episodes": len(pairs),
        "recovered": sum(a["success"] and not b["success"] for a, b in pairs),
        "regressed": sum(b["success"] and not a["success"] for a, b in pairs),
        "median_paired_p95_change_m": median(
            a["path_error_p95_m"] - b["path_error_p95_m"] for a, b in pairs
        ),
        "median_paired_within_tolerance_change": median(
            a["fraction_within_position_tolerance"]
            - b["fraction_within_position_tolerance"]
            for a, b in pairs
        ),
    }


def initialize(args, settings, plan):
    cases = {case["id"]: case for case in plan["evaluation"]["cases"]}
    seeds = plan["evaluation"]["seeds"]
    original, selected = {}, set()
    if args.mode == "replay":
        if args.case != settings["replay_case"] or not (
            args.previous_launch and args.previous_comparison
        ):
            raise ValueError(
                "Replay requires the declared replay case and both previous result files"
            )
        original = replay_inputs(args, plan)
        selected = {
            key
            for key, row in original["innovation_gate_pd"].items()
            if not row["success"] and not original["oracle_pd"][key]["success"]
        }
    else:
        seeds = settings["holdout"]["seeds"]
        cases = {
            row["id"]: {
                **cases[row.get("base_case", row["id"])],
                **{key: value for key, value in row.items() if key != "base_case"},
            }
            for row in settings["holdout"]["cases"]
        }
    if args.seed is not None:
        if args.seed not in seeds:
            raise ValueError("Requested seed is outside this split")
        seeds = [args.seed]
    return cases[args.case], seeds, original, selected


def evaluate(args, settings, routes, case, seeds, original, selected):
    names = (*CANDIDATES, "oracle_pd")
    if args.mode == "replay":
        names = (
            "innovation_gate_pd",
            "oracle_pd",
            *CANDIDATES[1:],
            "sim_drag_diagnostic_pd",
        )
    if "observer" in settings["controller"]:
        names = (*names, "disturbance_observer_pd")
    if "startup" in settings["controller"]:
        names = (*names, "startup_integral_pd", "trim_reset_diagnostic_pd")
    if args.methods:
        names = tuple(name for name in names if name in args.methods)
        if set(names) != set(args.methods):
            raise ValueError("Unknown methods for this mode")
    if "innovation_gate_pd" not in names:
        raise ValueError("Include the single-link baseline")
    args.out.mkdir(parents=True, exist_ok=False)
    results = {}
    for name in names:
        all_rows, trace_by_seed = [], {}
        for seed in seeds:
            control = controller(name, routes, settings["controller"])
            slots = sorted(
                slot for episode_seed, slot in selected if episode_seed == seed
            )
            trace = Trace(control, slots, settings["trace_every_s"]) if slots else None
            _, rows = score(
                routes, case, trace if trace is not None else control, False, [seed]
            )
            if trace is not None:
                trace_by_seed[str(seed)] = {"slots": slots, "samples": trace.rows}
            all_rows.extend(rows)
        horizon = case.get("horizon_s", routes.plan["evaluation"]["horizon_s"])
        result = {"metrics": routes.api.report(all_rows, horizon), "episodes": all_rows}
        if name in original:
            prior = [original[name][r["seed"], r["slot"]] for r in all_rows]
            result["reproduction"] = {
                "success_disagreements": sum(
                    a["success"] != b["success"] for a, b in zip(all_rows, prior)
                ),
                "max_abs_p95_change_m": max(
                    abs(a["path_error_p95_m"] - b["path_error_p95_m"])
                    for a, b in zip(all_rows, prior)
                ),
            }
        if trace_by_seed:
            write_json(
                args.out / f"{name}_traces.json",
                {"fields": Trace.CHANNELS, "seeds": trace_by_seed},
            )
        matched = [r for r in all_rows if (r["seed"], r["slot"]) in selected]
        baseline = results.get("innovation_gate_pd", result)["episodes"]
        result["vs_baseline"] = comparison(all_rows, baseline)
        if matched:
            reference = [r for r in baseline if (r["seed"], r["slot"]) in selected]
            result["previous_common_failures"] = {
                "metrics": routes.api.report(matched, horizon),
                "vs_baseline": comparison(matched, reference),
            }
        results[name] = result
        print(
            args.mode,
            case["id"],
            name,
            result["metrics"]["successes"],
            "/",
            len(all_rows),
            flush=True,
        )
        write_json(
            args.out / "comparison.json",
            {
                "schema": "cooperative-tracking-replay-results-v1",
                "mode": args.mode,
                "case": case,
                "seeds": seeds,
                "experiment_sha256": digest(args.experiment),
                "source_sha256": digest(args.source),
                "curriculum_sha256": digest(args.config),
                "replay_episode_ids": sorted(
                    [pair for pair in selected if pair[0] in seeds]
                ),
                "methods": results,
            },
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--mode", choices=("replay", "holdout"), required=True)
    cli.add_argument("--case", required=True)
    cli.add_argument("--config", type=Path, default=CONFIG)
    cli.add_argument("--experiment", type=Path, default=EXPERIMENT)
    cli.add_argument("--previous-launch", type=Path)
    cli.add_argument("--previous-comparison", type=Path)
    cli.add_argument("--seed", type=int)
    cli.add_argument("--methods", nargs="+")
    args = cli.parse_args()

    sys.path.insert(0, str(REPO))
    torch.set_num_threads(1)
    source = torch.load(args.source, map_location="cpu", weights_only=True)
    if not source.get("action_context") or source.get("observation_dim") != 28:
        raise ValueError("Expected the existing 28-feature action-context checkpoint")
    settings = read_json(args.experiment)
    if settings["schema"] != "cooperative-tracking-replay-v1" or settings[
        "clock_experiment_sha256"
    ] != digest(CLOCK_EXPERIMENT):
        raise ValueError("Tracking replay must match the declared clock experiment")
    reliability, calibration, delay, plan = load_plan(CLOCK_EXPERIMENT, "extended")
    holdout = settings["holdout"]["seeds"]
    prior = reliability["evaluation"]
    prior_seeds = set(
        prior["development_seeds"]
        + prior["confirmation_seeds"]
        + prior["extended_seeds"]
    )
    if prior_seeds.intersection(holdout) or len(set(holdout)) != len(holdout):
        raise ValueError("Holdout seeds must be distinct from the clock study")
    case, seeds, original, selected = initialize(args, settings, plan)
    with TemporaryDirectory(prefix="cooperative-tracking-replay-") as directory:
        sys.path.insert(0, str(prepare_runner(Path(directory)).parent))
        import cooperative_curriculum as api

        options = SimpleNamespace(
            repo=REPO,
            config=args.config,
            reference=None,
            fit_device="cpu",
            action_context=True,
        )
        course = api.Curriculum(options, evaluation_checkpoint=source)
        routes = ReliabilityRoutes(course, api, plan, delay, reliability, calibration)
        evaluate(args, settings, routes, case, seeds, original, selected)


if __name__ == "__main__":
    main()
