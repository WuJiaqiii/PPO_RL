"""Compare causal clock estimators under simulated link faults."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from continue_cooperative_v2 import digest, read_json, write_json
from evaluate_cooperative_v2_entry import paired_comparison
from run_cooperative_delay_alignment import (
    TimestampedRoutes,
    delay_ticks,
    timestamp_bias_seconds,
)
from run_cooperative_speed_transfer import score
from run_cooperative_timestamp_calibration import (
    EXPERIMENT as CALIBRATION_EXPERIMENT,
    FlightController,
    clock_batches,
    load_experiment as load_calibration,
)
from run_cooperative_v2 import CONFIG, REPO, prepare_runner


EXPERIMENT = REPO / "configs/cooperative_ablations/10_clock_reliability.json"
SPLITS = ("development", "confirmation", "extended")
METHODS = (
    "periodic_pd",
    "rtt_gate_pd",
    "rtt_gate_drift_pd",
    "innovation_gate_pd",
    "dual_link_pd",
    "oracle_pd",
)


def load_plan(path, split):
    reliability = read_json(path)
    if reliability.get(
        "schema"
    ) != "cooperative-clock-reliability-v1" or reliability.get(
        "calibration_experiment_sha256"
    ) != digest(
        CALIBRATION_EXPERIMENT
    ):
        raise ValueError(
            "The clock study must match its declared calibration experiment"
        )
    calibration, delay, route_plan = load_calibration(
        CALIBRATION_EXPERIMENT, "development"
    )
    options = reliability["evaluation"]
    seeds = [seed for name in SPLITS for seed in options[f"{name}_seeds"]]
    reused = set(
        calibration["evaluation"]["development_seeds"]
        + calibration["evaluation"]["confirmation_seeds"]
    )
    if (
        len(set(seeds)) != len(seeds)
        or set(seeds) & reused
        or min(len(options[f"{name}_seeds"]) for name in SPLITS) < 2
        or options["episodes_per_seed"] < 1
    ):
        raise ValueError("Use distinct scenario seeds for all evaluation splits")
    cases = {case["id"]: case for case in route_plan["evaluation"]["cases"]}
    expanded = [
        {
            **cases[case["base_case"]],
            **{k: v for k, v in case.items() if k != "base_case"},
        }
        for case in options["cases"]
    ]
    route_plan["evaluation"] = {
        **route_plan["evaluation"],
        "seeds": options[f"{split}_seeds"],
        "episodes_per_seed": options["episodes_per_seed"],
        "cases": expanded,
    }
    return reliability, calibration, delay, route_plan


def latest_batch(batches, eligible, steps):
    if not eligible[0].all():
        raise ValueError("An initial clock calibration is required before flight")
    tick = torch.arange(steps + 1)[:, None]
    latest = torch.zeros((steps + 1, eligible.shape[1]), dtype=torch.long)
    for i, completed in enumerate(batches.received_tick[1:], start=1):
        latest = torch.where((tick >= completed) & eligible[i], i, latest)
    return latest


def drift_slope(batches, eligible, settings, dt):
    """Fit the recent accepted offset estimates available at this point."""
    valid = eligible.T
    times = batches.received_tick.T * dt
    bias = batches.bias_seconds.T
    columns = valid.shape[1]
    index = torch.arange(columns).expand(valid.shape[0], -1)
    last = (
        torch.where(valid, index, -1)
        .topk(min(settings["drift_fit_batches"], columns), dim=1)
        .values
    )
    selected = last >= 0
    t = times.gather(1, last.clamp_min(0))
    b = bias.gather(1, last.clamp_min(0))
    n = selected.sum(dim=1, keepdim=True)
    dt_centered = t - (t * selected).sum(dim=1, keepdim=True) / n
    db_centered = b - (b * selected).sum(dim=1, keepdim=True) / n
    covariance = (dt_centered * db_centered * selected).sum(dim=1)
    variance = (dt_centered.square() * selected).sum(dim=1).clamp_min(1e-9)
    limit = settings["max_drift_ms_per_s"] / 1000.0
    slope = (covariance / variance).clamp(-limit, limit)
    return torch.where(n[:, 0] >= 3, slope, 0.0)


def forecast_trace(batches, eligible, latest, age, dt, settings):
    slopes = torch.stack(
        [
            drift_slope(batches, eligible[: i + 1], settings, dt)
            for i in range(len(eligible))
        ]
    ).gather(0, latest)
    elapsed = (age - settings["stale_after_s"]).clamp(0, settings["max_forecast_s"])
    return batches.bias_seconds.gather(0, latest) + slopes * elapsed


def innovation_filter(batches, low_rtt, settings, dt):
    accepted = [low_rtt[0]]
    last = torch.zeros(batches.delivered.shape[1], dtype=torch.long)
    slots = torch.arange(len(last))
    limit = settings["innovation_limit_ms"] / 1000.0
    for i, arrival in enumerate(batches.received_tick[1:], start=1):
        slope = drift_slope(batches, torch.stack(accepted), settings, dt)
        age = ((arrival - batches.received_tick[last, slots]) * dt).clamp_max(
            settings["max_forecast_s"]
        )
        expected = batches.bias_seconds[last, slots] + slope * age
        consistent = (batches.bias_seconds[i] - expected).abs() <= limit
        accept = batches.delivered[i] & (low_rtt[i] | consistent)
        accepted.append(accept)
        last = torch.where(accept, i, last)
    return torch.stack(accepted)


def clock_traces(case, steps, count, dt, seed, probe_settings, estimator):
    margin = estimator["rtt_margin_ms"] / 1000.0
    primary = clock_batches(
        case, steps, count, dt, seed, probe_settings, case.get("primary_events", ())
    )
    backup = clock_batches(
        case,
        steps,
        count,
        dt,
        seed + 1117009,
        probe_settings,
        case.get("backup_events", ()),
    )
    accepted_primary = primary.delivered & (
        primary.round_trip_seconds <= primary.round_trip_seconds[0] + margin
    )
    accepted_backup = backup.delivered & (
        backup.round_trip_seconds <= backup.round_trip_seconds[0] + margin
    )
    p_raw = latest_batch(primary, primary.delivered, steps)
    p_safe = latest_batch(primary, accepted_primary, steps)
    b_safe = latest_batch(backup, accepted_backup, steps)
    accepted_innovations = innovation_filter(primary, accepted_primary, estimator, dt)
    p_innovation = latest_batch(primary, accepted_innovations, steps)

    tick = torch.arange(steps + 1)[:, None]
    p_age = (tick - primary.received_tick.gather(0, p_safe)) * dt
    b_age = (tick - backup.received_tick.gather(0, b_safe)) * dt
    p_bias = primary.bias_seconds.gather(0, p_safe)
    b_bias = backup.bias_seconds.gather(0, b_safe)
    p_rtt = primary.round_trip_seconds.gather(0, p_safe)
    b_rtt = backup.round_trip_seconds.gather(0, b_safe)
    stale = estimator["stale_after_s"]
    forecast = forecast_trace(primary, accepted_primary, p_safe, p_age, dt, estimator)
    innovation_age = (tick - primary.received_tick.gather(0, p_innovation)) * dt
    innovation_forecast = forecast_trace(
        primary, accepted_innovations, p_innovation, innovation_age, dt, estimator
    )
    use_backup = (b_age <= stale) & ((p_age > stale) | (b_rtt + margin < p_rtt))

    traces = {
        "periodic_pd": primary.bias_seconds.gather(0, p_raw).float(),
        "rtt_gate_pd": p_bias.float(),
        "rtt_gate_drift_pd": forecast.float(),
        "innovation_gate_pd": innovation_forecast.float(),
        "dual_link_pd": torch.where(use_backup, b_bias, forecast).float(),
    }
    telemetry = {
        "primary_probe_batches_rejected": int(
            (primary.delivered & ~accepted_primary).sum()
        ),
        "primary_probe_batches_dropped": int((~primary.delivered).sum()),
        "high_rtt_batches_retained_by_innovation_gate": int(
            (accepted_innovations & ~accepted_primary).sum()
        ),
        "primary_stale_slots": int((p_age > stale).sum()),
        "backup_selected_slots": int(use_backup.sum()),
        "all_slots": use_backup.numel(),
    }
    return traces, telemetry


class ReliabilityRoutes(TimestampedRoutes):
    def __init__(self, course, api, plan, delay, reliability, calibration):
        super().__init__(course, api, plan, delay)
        self.reliability = reliability
        self.calibration = calibration

    def biases(self, case, steps, count, dt, seed):
        return clock_traces(
            case,
            steps,
            count,
            dt,
            seed,
            self.calibration["clock_probes"],
            self.reliability["estimator"],
        )

    def make_batch(self, plan, stage, level, case, count, seed):
        env = super().make_batch(plan, stage, level, case, count, seed)
        env.clock_bias, _ = self.biases(case, env.steps, env.n, env.dt, seed)
        return env


class ReliabilityController(FlightController):
    def age(self, env):
        if self.method == "oracle_pd":
            return super().age(env)
        return (
            env.signed_reported_age_s - env.clock_bias[self.method][env.clock]
        ).clamp(0, self.settings["maximum_age_ms"] / 1000.0)


def diagnostics(routes, case, smoke):
    settings = routes.plan["evaluation"]
    seeds = settings["seeds"][:1] if smoke else settings["seeds"]
    count = 4 if smoke else settings["episodes_per_seed"]
    dt = routes.course.plan["simulation"]["policy_step_s"]
    horizon = 4.0 if smoke else case.get("horizon_s", settings["horizon_s"])
    steps = round(horizon / dt)
    warmup = round(
        routes.course.plan["task_defaults"]["time_indexed_route_tracking"]["warmup_s"]
        / dt
    )
    errors, totals = {}, {}
    for seed in seeds:
        observed_ages = delay_ticks(
            case, steps, count, dt, seed, routes.study["maximum_sensor_delay_ms"]
        )
        bias = timestamp_bias_seconds(
            case, torch.arange(steps + 1)[:, None] - observed_ages, steps
        )
        traces, stats = routes.biases(case, steps, count, dt, seed)
        for name, estimate in traces.items():
            errors.setdefault(name, []).append(
                (estimate - bias).abs()[warmup:].flatten() * 1000
            )
        for key, value in stats.items():
            totals[key] = totals.get(key, 0) + value
    result = {}
    for mode, values in errors.items():
        delays = torch.cat(values)
        result[mode] = {
            "median_absolute_bias_error_ms": float(delays.median()),
            "p95_absolute_bias_error_ms": float(delays.quantile(0.95)),
        }
    return {"estimation_error": result, "telemetry": totals}


def evaluate(args, routes):
    settings = routes.plan["evaluation"]
    cases = [case for case in settings["cases"] if args.case in (None, case["id"])]
    if not cases:
        raise ValueError(f"Unknown clock reliability case: {args.case}")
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
            control = ReliabilityController(
                name, routes.api.fixed, routes.calibration["prediction"]
            )
            metrics, rows = score(routes, case, control, args.smoke)
            methods[name] = {"metrics": metrics, "episodes": rows}
            print(
                f"EVAL {case['id']} {name} {metrics['successes']}/{metrics['episodes']}",
                flush=True,
            )
        baseline = methods["periodic_pd"]["episodes"]
        for name in METHODS[1:]:
            methods[name]["paired_vs_periodic_pd"] = paired_comparison(
                methods[name]["episodes"], baseline
            )
        results[case["id"]] = {
            "clock": diagnostics(routes, case, args.smoke),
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
    cli.add_argument("--split", choices=SPLITS, default="development")
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()

    sys.path.insert(0, str(REPO))
    torch.set_num_threads(1)
    source = torch.load(args.source, map_location="cpu", weights_only=True)
    if not source.get("action_context") or source.get("observation_dim") != 28:
        raise ValueError("Expected the 28-feature action-context source checkpoint")
    reliability, calibration, delay, plan = load_plan(args.experiment, args.split)
    with TemporaryDirectory(prefix="cooperative-clock-reliability-") as directory:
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
        evaluate(args, routes)


if __name__ == "__main__":
    main()
