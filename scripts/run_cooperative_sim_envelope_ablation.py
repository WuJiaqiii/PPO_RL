"""Re-evaluate native straight-course levels under simulator-only limits."""

import argparse
from math import isfinite
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from continue_cooperative_v2 import digest, read_json, write_json
from run_cooperative_full_course_eval import (
    ABLATIONS,
    CONFIG,
    EXPERIMENT as COURSE_EXPERIMENT,
    REPO,
    CourseController,
    catalog,
    metric_report,
    paired,
    prepare_runner,
    study_inputs,
)


EXPERIMENT = ABLATIONS / "13_sim_envelope_ablation.json"
CONTROL = "disturbance_observer_pd"


def apply_limits(env, settings):
    profile = dict(env.profile)
    if "horizontal_velocity_scale_mps" in settings:
        horizontal = settings["horizontal_velocity_scale_mps"]
        profile["velocity_scale"] = [horizontal, horizontal, env.scale[2].item()]
        env.scale = env.scale.new_tensor(profile["velocity_scale"])
    if "tilt_limit_deg" in settings:
        tilt = settings["tilt_limit_deg"]
        if tilt > env.plant.cfg["physics"]["max_tilt_deg"]:
            raise ValueError("The requested tilt exceeds the simulator profile bound")
        profile["tilt_limit_deg"] = tilt
    env.profile = profile
    return {
        "horizontal_velocity_scale_mps": profile["velocity_scale"][0],
        "tilt_limit_deg": profile["tilt_limit_deg"],
        "acceleration_limit_mps2": profile["acceleration_limit"],
    }


@torch.inference_mode()
def rollout(course, api, controls, case, seed, count, settings):
    env = course.environment(case["number"] - 1, count, seed, holdout=True)
    limits = apply_limits(env, settings)
    controller = CourseController(CONTROL, api.fixed, {}, controls)
    stride = max(1, round(0.2 / env.dt))
    steady_from = env.steps - round(5.0 / env.dt)
    samples = torch.zeros(count)
    near_tilt_limit = torch.zeros(count)
    command_saturation = torch.zeros(count)
    steady_samples = torch.zeros(count)
    steady_speed = torch.zeros(count)
    steady_tilt = torch.zeros(count)
    axis = torch.nn.functional.normalize(env.vel[0, :, :2], dim=1)
    for _ in range(env.steps):
        command = controller(env)
        if env.clock > env.warmup and env.clock % stride == 0:
            live = env.active
            tilt = torch.rad2deg(env.vehicle.rot[:, 2, 2].clamp(-1.0, 1.0).acos())
            speed_along = (env.vehicle.vel[:, :2] * axis).sum(1)
            samples += live
            near_tilt_limit += live & (tilt >= limits["tilt_limit_deg"] - 0.25)
            command_saturation += live & (command[:, :2].abs().amax(dim=1) >= 0.989)
            if env.clock >= steady_from:
                steady_samples += live
                steady_speed += torch.where(live, speed_along, 0.0)
                steady_tilt += torch.where(live, tilt, 0.0)
        env.step(command)
        if not env.active.any():
            break
    error = ((env.pos[env.clock, :, :2] - env.vehicle.pos[:, :2]) * axis).sum(1)
    return {
        "limits": limits,
        "horizon_s": env.steps * env.dt,
        "episodes": [
            {
                **row,
                "seed": seed,
                "slot": slot,
                "end_along_track_lag_m": (
                    float(error[slot]) if env.active[slot] else None
                ),
                "last_5s_mean_along_speed_mps": (
                    float(steady_speed[slot] / steady_samples[slot])
                    if steady_samples[slot]
                    else None
                ),
                "last_5s_mean_tilt_deg": (
                    float(steady_tilt[slot] / steady_samples[slot])
                    if steady_samples[slot]
                    else None
                ),
                "near_tilt_limit_fraction": (
                    float(near_tilt_limit[slot] / samples[slot])
                    if samples[slot]
                    else None
                ),
                "horizontal_command_saturation_fraction": (
                    float(command_saturation[slot] / samples[slot])
                    if samples[slot]
                    else None
                ),
            }
            for slot, row in enumerate(env.cases())
        ],
    }


def validate_round(data, identity, methods, case, seed, count):
    if (
        data["identity"] != identity
        or tuple(data["methods"]) != tuple(methods)
        or data["case"] != case
    ):
        raise ValueError(f"Existing result does not match {case['id']}, seed {seed}")
    expected = [(seed, slot) for slot in range(count)]
    if any(
        [(x["seed"], x["slot"]) for x in entry["episodes"]] != expected
        for entry in data["methods"].values()
    ):
        raise ValueError(f"Incomplete paired episodes for {case['id']}, seed {seed}")


def summarize(output, split, cases, seeds, count, methods, identity, acceptance):
    gate = acceptance["acceptance"]
    base_count = len(acceptance["seeds"]) * acceptance["episodes_per_seed_per_level"]
    episodes_per_method = len(seeds) * count
    summary = {}
    for case in cases:
        groups = []
        for seed in seeds:
            data = read_json(output / "rounds" / case["id"] / f"{seed}.json")
            validate_round(data, identity, methods, case, seed, count)
            groups.append(data["methods"])
        full = {
            method: [row for group in groups for row in group[method]["episodes"]]
            for method in methods
        }
        level = {}
        for method, rows in full.items():
            limits = groups[0][method]["limits"]
            horizon = groups[0][method]["horizon_s"]
            if any(
                group[method]["limits"] != limits
                or group[method]["horizon_s"] != horizon
                for group in groups
            ):
                raise ValueError(f"Limits or horizon differ across {case['id']} seeds")
            metrics = metric_report(rows, horizon)
            for key in (
                "end_along_track_lag_m",
                "last_5s_mean_along_speed_mps",
                "near_tilt_limit_fraction",
                "horizontal_command_saturation_fraction",
            ):
                values = [row[key] for row in rows if row[key] is not None]
                if values:
                    metrics[f"median_{key}"] = median(values)
            level[method] = {
                "limits": limits,
                "metrics": metrics,
                "meets_original_course_gate": (
                    metrics["successes"] * base_count
                    >= gate["minimum_successes_per_level"] * episodes_per_method
                    and metrics["boundary_exits"] <= gate["max_boundary_exits"]
                    and metrics["spacing_safety_stops"]
                    <= gate["max_spacing_safety_stops"]
                ),
                "vs_baseline": paired(rows, full["baseline"]),
                "episodes": rows,
            }
        summary[case["id"]] = level
        for method, data in level.items():
            print(
                case["id"], method, data["metrics"]["successes"], "/", len(full[method])
            )
    write_json(
        output / f"summary_{split}.json",
        {
            "identity": identity,
            "split": split,
            "seeds": seeds,
            "episodes_per_case_per_method": episodes_per_method,
            "controller_rollouts": episodes_per_method * len(methods) * len(cases),
            "cases": summary,
        },
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("run", "summarize"))
    cli.add_argument("--source", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--experiment", default=EXPERIMENT, type=Path)
    cli.add_argument("--split", choices=("replay", "confirmation"), default="replay")
    cli.add_argument("--case", action="append")
    cli.add_argument("--seed", action="append", type=int)
    cli.add_argument("--shard", default="1/1")
    args = cli.parse_args()
    torch.set_num_threads(1)

    fixed_arg = SimpleNamespace(
        config=CONFIG,
        experiment=COURSE_EXPERIMENT,
        source=args.source,
        split="extended",
    )
    previous, plan, controls, fixed_identity = study_inputs(fixed_arg)
    experiment = read_json(args.experiment)
    methods = experiment["methods"]
    if (
        experiment["schema"] != "cooperative-sim-envelope-ablation-v1"
        or methods.get("baseline") != {}
    ):
        cli.error("Expected a simulator-envelope experiment with an unchanged baseline")
    if any(
        set(settings) - {"horizontal_velocity_scale_mps", "tilt_limit_deg"}
        or any(
            type(value) not in (int, float) or not isfinite(value) or value <= 0
            for value in settings.values()
        )
        for settings in methods.values()
    ):
        cli.error("Expected finite, positive values for the declared limits")
    splits = experiment["splits"]
    if (
        set(splits["replay"]) != set(previous["seeds"])
        or set(splits["confirmation"]).intersection(previous["seeds"])
        or any(not seeds or len(seeds) != len(set(seeds)) for seeds in splits.values())
    ):
        cli.error("Use the course 12 replay seeds and a distinct confirmation group")
    cases_all = {level["id"]: level for level in catalog(plan)}
    wanted = args.case or experiment["cases"]
    seeds = args.seed or splits[args.split]
    if len(wanted) != len(set(wanted)) or set(wanted) - set(experiment["cases"]):
        cli.error(
            "Scenario selection must use distinct cases declared in the experiment"
        )
    if len(seeds) != len(set(seeds)) or set(seeds) - set(splits[args.split]):
        cli.error("Seed selection must use distinct seeds declared for this split")
    cases = [cases_all[name] for name in wanted]
    stages = {stage["id"]: stage for stage in plan["stages"]}
    if any(
        case["task"] != "time_indexed_route_tracking"
        or stages[case["stage"]]["moving_reference_profiles"][
            case["scenario"]["reference_profile"]
        ]["pattern"]
        != "straight_level"
        for case in cases
    ):
        cli.error("Along-track diagnostics require a straight, level scheduled route")
    count = previous["episodes_per_seed"]
    identity = {
        "fixed": fixed_identity,
        "runner_sha256": digest(Path(__file__)),
        "experiment_sha256": digest(args.experiment),
        "controller": CONTROL,
    }
    if args.mode == "summarize":
        summarize(
            args.out,
            args.split,
            cases,
            seeds,
            count,
            methods,
            identity,
            plan["evaluation"]["independent_holdout"],
        )
        return

    shard, total = map(int, args.shard.split("/"))
    if not 1 <= shard <= total:
        cli.error("Shard must be k/n with 1 <= k <= n")
    work = [(case, seed) for case in cases for seed in seeds]
    source = torch.load(args.source, map_location="cpu", weights_only=True)
    if not source.get("action_context") or source.get("observation_dim") != 28:
        cli.error("Expected the existing 28-feature action-context checkpoint")
    sys.path.insert(0, str(REPO))
    with TemporaryDirectory(prefix="cooperative-envelope-") as directory:
        sys.path.insert(0, str(prepare_runner(Path(directory)).parent))
        import cooperative_curriculum as api

        options = SimpleNamespace(
            repo=REPO,
            config=CONFIG,
            reference=None,
            fit_device="cpu",
            action_context=True,
        )
        course = api.Curriculum(options, evaluation_checkpoint=source)
        for case, seed in work[shard - 1 :: total]:
            path = args.out / "rounds" / case["id"] / f"{seed}.json"
            if path.exists():
                validate_round(read_json(path), identity, methods, case, seed, count)
                continue
            results = {}
            for name, settings in methods.items():
                result = rollout(course, api, controls, case, seed, count, settings)
                results[name] = result
                print(
                    case["id"],
                    seed,
                    name,
                    sum(row["success"] for row in result["episodes"]),
                    "/",
                    count,
                    flush=True,
                )
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, {"identity": identity, "case": case, "methods": results})


if __name__ == "__main__":
    main()
