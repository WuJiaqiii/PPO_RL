"""Compare clock calibration on scheduled routes in the simulator."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import NamedTuple

import torch

from continue_cooperative_v2 import digest, read_json, write_json
from evaluate_cooperative_v2_entry import paired_comparison
from run_cooperative_delay_alignment import (
    EXPERIMENT as DELAY_EXPERIMENT,
    TimestampedRoutes,
    delay_ticks,
    load_plan,
    timestamp_bias_seconds,
)
from run_cooperative_speed_transfer import score
from run_cooperative_v2 import CONFIG, REPO, prepare_runner


EXPERIMENT = REPO / "configs/cooperative_ablations/09_timestamp_calibration.json"
METHODS = (
    "uncalibrated_pd",
    "preflight_pd",
    "periodic_pd",
    "periodic_acceleration_pd",
    "oracle_pd",
)


def load_experiment(path, split):
    plan = read_json(path)
    if plan.get("schema") != "cooperative-timestamp-calibration-v1" or plan.get(
        "delay_experiment_sha256"
    ) != digest(DELAY_EXPERIMENT):
        raise ValueError(
            "The calibration plan must match its declared delay experiment"
        )
    delay_study, course_plan = load_plan(DELAY_EXPERIMENT, "development")
    base_eval = course_plan["evaluation"]
    by_id = {case["id"]: case for case in base_eval["cases"]}
    evaluation = plan["evaluation"]
    dev, confirm = (
        evaluation[f"{name}_seeds"] for name in ("development", "confirmation")
    )
    excluded = set(delay_study["evaluation"]["development_seeds"])
    excluded.update(delay_study["evaluation"]["confirmation_seeds"])
    if (
        min(len(dev), len(confirm)) < 2
        or len(set(dev + confirm)) != len(dev + confirm)
        or (set(dev + confirm) & excluded)
    ):
        raise ValueError(
            "Use distinct evaluation seeds outside the previous delay experiments"
        )
    cases = [
        {
            **by_id[case["base_case"]],
            **{k: v for k, v in case.items() if k != "base_case"},
        }
        for case in evaluation["cases"]
    ]
    course_plan["evaluation"] = {
        **base_eval,
        "seeds": evaluation[f"{split}_seeds"],
        "episodes_per_seed": evaluation["episodes_per_seed"],
        "cases": cases,
    }
    return plan, delay_study, course_plan


class ClockBatches(NamedTuple):
    received_tick: torch.Tensor
    bias_seconds: torch.Tensor
    round_trip_seconds: torch.Tensor
    delivered: torch.Tensor


def clock_batches(case, steps, count, dt, seed, settings, events=()):
    """Simulate measured timestamps and delivery for each probe batch."""
    repeat = round(settings["period_s"] / dt)
    total = settings["samples_per_batch"]
    keep = settings["keep_fastest"]
    if repeat < 1 or not 1 <= keep <= total:
        raise ValueError("Invalid period or number of clock probe samples")

    rng = torch.Generator().manual_seed(seed + 753139)
    ping = torch.arange(repeat, steps + 1, repeat, dtype=torch.float64) * dt
    # The first probe batch is completed before flight.
    ping = torch.cat((ping.new_tensor([-0.25]), ping))
    forward_excess = torch.full_like(ping, case.get("probe_forward_excess_ms", 0))
    reverse_excess = torch.zeros_like(ping)
    delivered = torch.ones_like(ping, dtype=torch.bool)
    for event in events:
        during = (ping >= event["start_s"]) & (ping < event["end_s"])
        forward_excess += during * event.get("forward_ms", 0)
        reverse_excess += during * event.get("reverse_ms", 0)
        if event.get("drop"):
            delivered &= ~during
    shape = (len(ping), count, total)
    base_ms = settings["one_way_base_ms"]
    spread_ms = settings["one_way_spread_ms"]
    forward = (
        base_ms
        + spread_ms * torch.rand(shape, generator=rng, dtype=torch.float64)
        + forward_excess[:, None, None]
    ) / 1000.0
    reverse = (
        base_ms
        + spread_ms * torch.rand(shape, generator=rng, dtype=torch.float64)
        + reverse_excess[:, None, None]
    ) / 1000.0
    t1 = ping[:, None, None]
    sensor_receive = t1 + forward
    sensor_send = sensor_receive + settings["remote_processing_ms"] / 1000.0
    t4 = sensor_send + reverse
    noise = settings["remote_timestamp_noise_ms"] / 1000.0
    t2 = sensor_receive - timestamp_bias_seconds(case, sensor_receive / dt, steps)
    t3 = sensor_send - timestamp_bias_seconds(case, sensor_send / dt, steps)
    t2 = t2 + noise * torch.randn(shape, generator=rng, dtype=torch.float64)
    t3 = t3 + noise * torch.randn(shape, generator=rng, dtype=torch.float64)

    # The age bias has the opposite sign to the sensor clock offset.
    estimates = -0.5 * ((t2 - t1) + (t3 - t4))
    round_trip = (t4 - t1) - (t3 - t2)
    fastest = round_trip.argsort(dim=-1)[..., :keep]
    bias = estimates.gather(-1, fastest).median(dim=-1).values
    measured_rtt = round_trip.gather(-1, fastest).median(dim=-1).values
    received = (t4.amax(dim=-1) / dt).ceil().long().clamp_min(0)
    if (received[0] != 0).any() or (received.diff(dim=0) <= 0).any():
        raise ValueError(
            "Clock probe batches must finish in order, beginning before flight"
        )
    return ClockBatches(
        received, bias, measured_rtt, delivered[:, None].expand_as(received)
    )


def clock_estimates(case, steps, count, dt, seed, settings):
    """Return preflight and periodic offsets for the original calibration study."""
    received, batches, _, _ = clock_batches(case, steps, count, dt, seed, settings)
    ticks = torch.arange(steps + 1).repeat(count, 1)
    index = torch.searchsorted(received.T.contiguous(), ticks, right=True).T - 1
    periodic = batches.gather(0, index).float()
    return batches[0].float(), periodic


class CalibrationRoutes(TimestampedRoutes):
    def __init__(self, course, api, plan, delay_study, experiment):
        super().__init__(course, api, plan, delay_study)
        self.experiment = experiment

    def make_batch(self, plan, stage, level, case, count, seed):
        env = super().make_batch(plan, stage, level, case, count, seed)
        env.preflight_bias_s, env.periodic_bias_s = clock_estimates(
            case,
            env.steps,
            count,
            env.dt,
            seed,
            self.experiment["clock_probes"],
        )
        return env


class FlightController:
    def __init__(self, method, fixed, settings):
        self.method, self.fixed, self.settings = method, fixed, settings

    def age(self, env):
        if self.method == "oracle_pd":
            return env.delays * env.dt
        if self.method == "uncalibrated_pd":
            return env.reported_age_s
        bias = (
            env.preflight_bias_s
            if self.method == "preflight_pd"
            else env.periodic_bias_s[env.clock]
        )
        return (env.signed_reported_age_s - bias).clamp(
            0, self.settings["maximum_age_ms"] / 1000.0
        )

    def acceleration(self, env, velocity):
        timestamp = env.clock * env.dt - env.signed_reported_age_s
        if env.clock == 0:
            self.previous_timestamp = timestamp
            self.previous_velocity = velocity
            self.filtered_acceleration = torch.zeros_like(velocity)
        interval = timestamp - self.previous_timestamp
        fresh = interval >= env.dt / 2
        measured = (velocity - self.previous_velocity) / interval.clamp_min(env.dt / 2)[
            :, None
        ]
        magnitude = measured.norm(dim=1, keepdim=True).clamp_min(1e-8)
        bound = self.settings["maximum_acceleration_mps2"]
        measured = measured * (bound / magnitude).clamp_max(1)
        estimate = torch.lerp(
            self.filtered_acceleration,
            measured,
            self.settings["acceleration_filter_fraction"],
        )
        self.previous_timestamp = torch.where(fresh, timestamp, self.previous_timestamp)
        self.previous_velocity = torch.where(
            fresh[:, None], velocity, self.previous_velocity
        )
        self.filtered_acceleration = torch.where(
            fresh[:, None], estimate, self.filtered_acceleration
        )
        return self.filtered_acceleration

    def __call__(self, env):
        age = self.age(env)[:, None]
        position_error = env.observation[:, :3] * 2
        velocity_error = env.observation[:, 3:6] * 2
        reference_velocity = env.vel[env.clock]
        velocity = reference_velocity - velocity_error
        position_error = position_error - age * velocity
        if self.method == "periodic_acceleration_pd":
            correction = self.acceleration(env, velocity)
            position_error = position_error - 0.5 * correction * age.square()
            velocity = velocity + correction * age
            velocity_error = reference_velocity - velocity
        desired_acceleration = (
            env.acc[env.clock]
            + self.fixed.KP * position_error
            + self.fixed.KD * velocity_error
        )
        return (
            (velocity + desired_acceleration / env.profile["velocity_gain"]) / env.scale
        ).clamp(-0.99, 0.99)


def calibration_diagnostics(routes, case, smoke):
    settings = routes.plan["evaluation"]
    seeds = settings["seeds"][:1] if smoke else settings["seeds"]
    dt = routes.course.plan["simulation"]["policy_step_s"]
    horizon = 4.0 if smoke else case.get("horizon_s", settings["horizon_s"])
    steps = round(horizon / dt)
    count = 4 if smoke else settings["episodes_per_seed"]
    max_delay = routes.study["maximum_sensor_delay_ms"]
    before, after = [], []
    for seed in seeds:
        ages = delay_ticks(case, steps, count, dt, seed, max_delay)
        unshifted_clock = torch.arange(steps + 1)[:, None] - ages
        bias = timestamp_bias_seconds(case, unshifted_clock, steps)
        preflight, periodic = clock_estimates(
            case, steps, count, dt, seed, routes.experiment["clock_probes"]
        )
        before.append((preflight.expand_as(periodic) - bias).abs().flatten() * 1000)
        after.append((periodic - bias).abs().flatten() * 1000)
    result = {}
    for kind, values in (("preflight", before), ("periodic", after)):
        absolute = torch.cat(values)
        result[kind] = {
            "median_absolute_bias_error_ms": float(absolute.median()),
            "p95_absolute_bias_error_ms": float(absolute.quantile(0.95)),
        }
    return result


def evaluate(args, routes):
    settings = routes.plan["evaluation"]
    cases = [case for case in settings["cases"] if args.case in (None, case["id"])]
    if not cases:
        raise ValueError(f"Unknown calibration scenario: {args.case}")
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(
        args.out / "launch.json",
        {
            "split": args.split,
            "case_seeds": settings["seeds"],
            "cases": cases,
            "experiment_sha256": digest(args.experiment),
            "curriculum_sha256": digest(args.config),
            "source_sha256": digest(args.source),
            "smoke": args.smoke,
        },
    )
    results = {}
    for case in cases:
        methods = {}
        for name in METHODS:
            controller = FlightController(
                name, routes.api.fixed, routes.experiment["prediction"]
            )
            metrics, episodes = score(routes, case, controller, args.smoke)
            methods[name] = {"metrics": metrics, "episodes": episodes}
            print(
                f"EVAL {case['id']} {name} {metrics['successes']}/{metrics['episodes']}",
                flush=True,
            )
        for name in METHODS[1:]:
            methods[name]["paired_vs_uncalibrated_pd"] = paired_comparison(
                methods[name]["episodes"],
                methods["uncalibrated_pd"]["episodes"],
            )
        methods["periodic_acceleration_pd"]["paired_vs_periodic_pd"] = (
            paired_comparison(
                methods["periodic_acceleration_pd"]["episodes"],
                methods["periodic_pd"]["episodes"],
            )
        )
        results[case["id"]] = {
            "clock_bias_diagnostics": calibration_diagnostics(routes, case, args.smoke),
            "methods": methods,
        }
        write_json(args.out / "comparison.json", results)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--config", type=Path, default=CONFIG)
    cli.add_argument("--experiment", type=Path, default=EXPERIMENT)
    cli.add_argument("--case")
    cli.add_argument(
        "--split", choices=("development", "confirmation"), default="development"
    )
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()

    sys.path.insert(0, str(REPO))
    torch.set_num_threads(1)
    source = torch.load(args.source, map_location="cpu", weights_only=True)
    if not source.get("action_context") or source.get("observation_dim") != 28:
        raise ValueError("Expected the 28-feature action-context source checkpoint")
    experiment, delay_study, plan = load_experiment(args.experiment, args.split)
    with TemporaryDirectory(prefix="cooperative-timestamp-calibration-") as directory:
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
        routes = CalibrationRoutes(course, api, plan, delay_study, experiment)
        evaluate(args, routes)


if __name__ == "__main__":
    main()
