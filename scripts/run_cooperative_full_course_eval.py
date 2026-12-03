"""Evaluate frozen route controllers on the original 52-level curriculum."""

import argparse
from math import ceil
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import yaml

from continue_cooperative_v2 import digest, read_json, write_json
from run_cooperative_tracking_replay import TrackingController, comparison
from run_cooperative_v2 import CONFIG, REPO, prepare_runner


ABLATIONS = REPO / "configs/cooperative_ablations"
EXPERIMENT = ABLATIONS / "12_full_course_controller_eval.json"
REPLAY_FILES = (
    ABLATIONS / "11_tracking_replay.json",
    ABLATIONS / "11_tracking_replay_observer.json",
    ABLATIONS / "11_tracking_replay_startup.json",
)
METHODS = (
    "original_pd",
    "aligned_pd",
    "reference_preview_pd",
    "integral_pd",
    "preview_integral_pd",
    "startup_integral_pd",
    "disturbance_observer_pd",
)


class CourseController(TrackingController):
    def age(self, env):
        # The original curriculum generates age from each reported sample's
        # timestamp. It has observation delay, but no clock-bias injection.
        return env.delays.clamp_max(env.clock) * env.dt


def study_inputs(args):
    config = read_json(args.experiment)
    curriculum_hash = digest(args.config)
    if config.get("schema") != "cooperative-full-course-controller-eval-v1":
        raise ValueError("Unsupported evaluation configuration")
    if curriculum_hash != config["curriculum_sha256"]:
        raise ValueError("The experiment must identify the original curriculum by hash")
    if (
        tuple(config["methods"]) != METHODS
        or len(config["seeds"]) != len(set(config["seeds"]))
        or config["episodes_per_seed"] < 1
        or not 1 <= config["splits"][args.split] <= len(config["seeds"])
    ):
        raise ValueError("Invalid evaluation grid")
    plan = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    previous_seeds = set()
    controls = {}
    for previous_file in REPLAY_FILES:
        previous = read_json(previous_file)
        previous_seeds.update(previous["holdout"]["seeds"])
        for key, value in previous["controller"].items():
            if key in controls and controls[key] != value:
                raise ValueError(f"Previous controllers disagree on {key}")
            controls[key] = value
    clock_folds = read_json(ABLATIONS / "10_clock_reliability.json")["evaluation"]
    previous_seeds.update(
        seed
        for split in ("development", "confirmation", "extended")
        for seed in clock_folds[f"{split}_seeds"]
    )
    previous_seeds.update(plan["evaluation"]["development"]["seeds"])
    previous_seeds.update(plan["evaluation"]["independent_holdout"]["seeds"])
    if previous_seeds.intersection(config["seeds"]):
        raise ValueError("Generalization evaluation requires fresh scenario seeds")
    identity = {
        "experiment_sha256": digest(args.experiment),
        "curriculum_sha256": curriculum_hash,
        "checkpoint_sha256": digest(args.source),
        "runner_sha256": digest(Path(__file__)),
        "controller_sha256": digest(
            REPO / "scripts/run_cooperative_tracking_replay.py"
        ),
        "controller_config_sha256": {path.name: digest(path) for path in REPLAY_FILES},
        "archive_sha256": digest(REPO / "docs/cooperative-flight/source_snapshot.zip"),
        "archive_patch_sha256": digest(REPO / "scripts/cooperative_v2_runner.patch"),
        "torch_version": str(torch.__version__),
        "holdout_only_templates": True,
        "timing_mode": "native_course_delay_unbiased_timestamp",
    }
    return config, plan, controls, identity


def catalog(plan):
    return [
        {
            "number": number,
            "stage": stage["id"],
            "id": level["id"],
            "task": level.get("task", stage["task"]),
            "wind": level["wind"],
            "sensor_delay": level["sensor_delay"],
            "scenario": level,
        }
        for number, (stage, level) in enumerate(
            ((stage, level) for stage in plan["stages"] for level in stage["levels"]), 1
        )
    ]


@torch.inference_mode()
def rollout(course, api, level, count, seed, method, controls):
    env = course.environment(level, count, seed, holdout=True)
    action = (
        CourseController(method, api.fixed, {}, controls)
        if method != "original_pd"
        else None
    )
    max_speed = torch.zeros(count)
    observer_used = torch.zeros(count, dtype=torch.bool)
    for _ in range(env.steps):
        if method in ("aligned_pd", "original_pd"):
            observed = (env.vel[env.clock, :, :2] - env.observation[:, 3:5] * 2).norm(
                dim=1
            )
            max_speed = torch.maximum(max_speed, observed.masked_fill(~env.active, 0))
        command = env.teacher() if action is None else action(env)
        if method == "disturbance_observer_pd":
            observer_used |= env.active & (action.disturbance_coefficient != 0)
        env.step(command)
        if not env.active.any():
            break
    rows = [{**row, "seed": seed, "slot": slot} for slot, row in enumerate(env.cases())]
    return (
        rows,
        env.steps * env.dt,
        int(observer_used.sum()),
        float(max_speed.max()),
        bool((env.delays == 0).all()),
    )


def evaluate_level(course, api, level, count, seed, controls):
    methods = {}
    original, horizon, _, max_speed, zero_age = rollout(
        course, api, level, count, seed, "original_pd", controls
    )
    methods["original_pd"] = {"episodes": original}
    if zero_age:
        # The two PD formulas are identical at zero sensor age.
        aligned = original
    else:
        aligned, _, _, max_speed, _ = rollout(
            course, api, level, count, seed, "aligned_pd", controls
        )
    methods["aligned_pd"] = {"episodes": aligned}
    if zero_age:
        methods["aligned_pd"]["identical_to_original_at_zero_delay"] = True
    for method in METHODS[2:]:
        if (
            method == "disturbance_observer_pd"
            and max_speed < controls["observer"]["minimum_speed_mps"]
        ):
            # No slot ever reaches the activation threshold on the aligned
            # trajectory. The zero-initialized observer therefore stays zero.
            methods[method] = {
                "episodes": aligned,
                "observer_active_episodes": 0,
                "identical_to_aligned_by_activation_threshold": True,
            }
            continue
        rows, _, observer_used, _, _ = rollout(
            course, api, level, count, seed, method, controls
        )
        methods[method] = {"episodes": rows}
        if method == "disturbance_observer_pd":
            methods[method]["observer_active_episodes"] = observer_used
    return {"horizon_s": horizon, "methods": methods}


def verify_round(payload, level, seed, count, identity):
    if (
        payload["identity"] != identity
        or payload["level"] != level
        or payload["seed"] != seed
        or tuple(payload["methods"]) != METHODS
    ):
        raise ValueError(
            f"Saved round does not match the requested inputs: {level['id']} seed {seed}"
        )
    expected = [(seed, slot) for slot in range(count)]
    for method in payload["methods"].values():
        if [(row["seed"], row["slot"]) for row in method["episodes"]] != expected:
            raise ValueError(
                f"Missing or misordered episodes: {level['id']} seed {seed}"
            )


def metric_report(rows, horizon):
    result = {
        "episodes": len(rows),
        "successes": sum(row["success"] for row in rows),
        "boundary_exits": sum(row["boundary_exit"] for row in rows),
        "spacing_safety_stops": sum(row["spacing_safety_stop"] for row in rows),
    }
    for key in (
        "fraction_in_spacing_band",
        "fraction_within_position_tolerance",
        "path_error_p95_m",
        "arrival_time_s",
        "terminal_speed_mps",
        "spacing_recovery_time_s",
    ):
        values = [row[key] for row in rows if row.get(key) is not None]
        if values:
            result[f"median_{key}"] = median(values)
    if "median_path_error_p95_m" in result:
        by_error = sorted(row["path_error_p95_m"] for row in rows)
        tail = by_error[-ceil(len(by_error) / 10) :]
        result["worst_decile_mean_path_error_p95_m"] = sum(tail) / len(tail)
    if "arrival_time_s" in rows[0]:
        result["mean_time_with_timeouts_s"] = sum(
            row["arrival_time_s"] if row["arrival_time_s"] is not None else horizon
            for row in rows
        ) / len(rows)
    return result


def paired(rows, baseline):
    if (
        "path_error_p95_m" in rows[0]
        and "fraction_within_position_tolerance" in rows[0]
    ):
        return comparison(rows, baseline)
    existing = {(r["seed"], r["slot"]): r for r in baseline}
    pairs = [(r, existing[r["seed"], r["slot"]]) for r in rows]
    change = {
        "episodes": len(pairs),
        "recovered": sum(a["success"] and not b["success"] for a, b in pairs),
        "regressed": sum(b["success"] and not a["success"] for a, b in pairs),
    }
    if "path_error_p95_m" in rows[0]:
        change["median_paired_p95_change_m"] = median(
            a["path_error_p95_m"] - b["path_error_p95_m"] for a, b in pairs
        )
    if "arrival_time_s" in rows[0]:
        jointly_successful = [
            a["arrival_time_s"] - b["arrival_time_s"]
            for a, b in pairs
            if a["success"] and b["success"]
        ]
        if jointly_successful:
            change["median_paired_arrival_time_change_s"] = median(jointly_successful)
    return change


def summarize(args, levels, seeds, count, plan, identity):
    holdout = plan["evaluation"]["independent_holdout"]
    acceptance = holdout["acceptance"]
    configured_count = len(holdout["seeds"]) * holdout["episodes_per_seed_per_level"]
    total = count * len(seeds)
    minimum = ceil(total * acceptance["minimum_successes_per_level"] / configured_count)
    allowed = (
        total
        * acceptance["max_extra_old_course_failures_per_128_episodes"]
        // configured_count
    )
    output = {}
    for level in levels:
        records = []
        for seed in seeds:
            path = args.out / "rounds" / level["id"] / f"{seed}.json"
            record = read_json(path)
            verify_round(record, level, seed, count, identity)
            records.append(record)
        assert len({r["horizon_s"] for r in records}) == 1
        horizon = records[0]["horizon_s"]
        rows_by_method = {
            name: [row for r in records for row in r["methods"][name]["episodes"]]
            for name in METHODS
        }
        baseline_metrics = metric_report(rows_by_method["original_pd"], horizon)
        methods = {}
        for name, rows in rows_by_method.items():
            metrics = metric_report(rows, horizon)
            delta = metrics["successes"] - baseline_metrics["successes"]
            loss_margin_ok = delta >= -allowed
            tail_delta = None
            if "median_path_error_p95_m" in metrics:
                tail_delta = (
                    metrics["median_path_error_p95_m"]
                    - baseline_metrics["median_path_error_p95_m"]
                )
            methods[name] = {
                "metrics": metrics,
                "meets_course_success_and_safety_gate": (
                    metrics["successes"] >= minimum
                    and metrics["boundary_exits"] <= acceptance["max_boundary_exits"]
                    and metrics["spacing_safety_stops"]
                    <= acceptance["max_spacing_safety_stops"]
                ),
                "within_course_pd_regression_limits": (
                    loss_margin_ok
                    and (
                        tail_delta is None
                        or tail_delta
                        <= acceptance["max_old_course_median_episode_p95_increase_m"]
                        + 1e-9
                    )
                ),
                "vs_original_pd": paired(rows, rows_by_method["original_pd"]),
                "vs_aligned_pd": paired(rows, rows_by_method["aligned_pd"]),
                "successes_by_seed": {
                    seed: sum(r["success"] for r in rows if r["seed"] == seed)
                    for seed in seeds
                },
            }
            if name == "disturbance_observer_pd":
                methods[name]["observer_active_episodes"] = sum(
                    r["methods"][name]["observer_active_episodes"] for r in records
                )
        output[level["id"]] = {**level, "horizon_s": horizon, "methods": methods}
    totals = {
        name: {
            "successes": sum(
                l["methods"][name]["metrics"]["successes"] for l in output.values()
            ),
            "episodes": len(levels) * total,
            "levels_passing": sum(
                l["methods"][name]["meets_course_success_and_safety_gate"]
                for l in output.values()
            ),
            "levels_within_regression_limits": sum(
                l["methods"][name]["within_course_pd_regression_limits"]
                for l in output.values()
            ),
        }
        for name in METHODS
    }
    write_json(
        args.out / f"summary_{args.split}.json",
        {
            "schema": "cooperative-full-course-controller-results-v1",
            "identity": identity,
            "split": args.split,
            "seeds": seeds,
            "episodes_per_level_per_method": total,
            "minimum_course_successes": minimum,
            "allowed_losses_vs_original_pd": allowed,
            "levels_evaluated": len(levels),
            "controller_episode_comparisons": len(levels) * total * len(METHODS),
            "totals": totals,
            "levels": output,
        },
    )
    for name, report in totals.items():
        print(name, report, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("run", "summarize"))
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--config", type=Path, default=CONFIG)
    cli.add_argument("--experiment", type=Path, default=EXPERIMENT)
    cli.add_argument(
        "--split", choices=("pilot", "standard", "extended"), default="standard"
    )
    cli.add_argument("--shard", default="1/1")
    cli.add_argument("--level", action="append")
    args = cli.parse_args()
    torch.set_num_threads(1)
    config, plan, controls, identity = study_inputs(args)
    levels = catalog(plan)
    if args.level:
        unknown = set(args.level) - {level["id"] for level in levels}
        if unknown:
            raise ValueError(f"Unknown levels: {sorted(unknown)}")
        levels = [level for level in levels if level["id"] in args.level]
    seeds = config["seeds"][: config["splits"][args.split]]
    count = config["episodes_per_seed"]
    if args.action == "summarize":
        summarize(args, levels, seeds, count, plan, identity)
        return

    shard, total_shards = map(int, args.shard.split("/"))
    if not 1 <= shard <= total_shards:
        raise ValueError("Shard must be k/n with 1 <= k <= n")
    # Run level jobs in order within a shard, covering all levels on the first
    # seed before starting the later seeds.
    levels = levels[shard - 1 :: total_shards]
    sys.path.insert(0, str(REPO))
    source = torch.load(args.source, map_location="cpu", weights_only=True)
    if not source.get("action_context") or source.get("observation_dim") != 28:
        raise ValueError("Expected the existing 28-feature action-context checkpoint")
    with TemporaryDirectory(prefix="cooperative-full-course-eval-") as directory:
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
        for seed in seeds:
            for level in levels:
                path = args.out / "rounds" / level["id"] / f"{seed}.json"
                if path.exists():
                    verify_round(read_json(path), level, seed, count, identity)
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                data = evaluate_level(
                    course, api, level["number"] - 1, count, seed, controls
                )
                result = {
                    "identity": identity,
                    "level": level,
                    "seed": seed,
                    **data,
                }
                verify_round(result, level, seed, count, identity)
                write_json(path, result)
                print(
                    seed,
                    level["number"],
                    level["id"],
                    "/".join(
                        str(sum(r["success"] for r in m["episodes"]))
                        for m in data["methods"].values()
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
