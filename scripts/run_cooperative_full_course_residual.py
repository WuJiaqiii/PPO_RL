"""Fit and evaluate bounded residual policies on the native simulator curriculum."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from continue_cooperative_v2 import digest, read_json, write_json
from run_cooperative_delay_alignment import aligned_command
from run_cooperative_full_course_eval import (
    ABLATIONS,
    CONFIG,
    EXPERIMENT as FIXED_EXPERIMENT,
    REPO,
    CourseController,
    catalog,
    metric_report,
    paired,
    prepare_runner,
    study_inputs,
    verify_round,
)
from run_cooperative_speed_transfer import train


EXPERIMENT = ABLATIONS / "12_full_course_residual.json"
SCHEMA = "cooperative-full-course-residual-v1"
BASES = {
    "aligned_residual": "aligned_pd",
    "integral_residual": "integral_pd",
    "observer_residual": "disturbance_observer_pd",
}


class TrainingRoutes:
    def __init__(self, course, api, plan, controls):
        self.course = course
        self.api = api
        self.plan = plan
        self.controls = controls
        self.profile = course.profile

    def environment(self, case, horizon, count, seed):
        # Each training cell retains the native duration, action range and scoring.
        return self.course.environment(case["number"] - 1, count, seed, holdout=False)


def policy_for(routes, base, arm, source):
    class CourseResidual(base):
        def baseline(self, env):
            # The trainer can observe and command more than once per decision.
            if not hasattr(env, "residual_controller"):
                env.residual_controller = CourseController(
                    BASES[arm], routes.api.fixed, {}, routes.controls
                )
                env.residual_command_tick = -1
            if env.residual_command_tick != env.clock:
                env.residual_nominal_command = env.residual_controller(env)
                env.residual_command_tick = env.clock
            return env.residual_nominal_command

        def record_applied(self, env, action):
            if arm == "observer_residual":
                env.residual_controller.command_history[env.clock] = (
                    action * env.scale
                )[:, :2]
            return action

        def command(self, env, residual):
            return self.record_applied(env, super().command(env, residual))

        def training_teacher(self, env):
            self.baseline(env)
            env.reported_age_s = env.residual_controller.age(env)
            # Access to simulated wind and drag is limited to the BC teacher.
            action = aligned_command(env, routes.api.fixed, compensate=True)
            return self.record_applied(env, action)

        def observe(self, env):
            nominal = self.baseline(env)
            state = routes.course.encode_observation(env.observation, env)
            age = env.residual_controller.age(env)[:, None] / 0.2
            return torch.cat((state, age, nominal), dim=1)

    return CourseResidual(
        routes.course, routes.plan["ppo"], routes.course.observation_dim + 4
    )


def load_plan(args, levels):
    plan = read_json(args.experiment)
    available = {level["id"]: level for level in levels}
    training = plan["training_levels"]
    seeds = plan["training"]["seeds"]
    ppo = plan["ppo"]
    rollout_seed = plan["training"]["rollout_seed"]
    if (
        plan["schema"] != SCHEMA
        or not training
        or len(training) != len(set(training))
        or set(training) - available.keys()
        or sorted(seeds) != sorted(set(seeds))
        or not all(type(seed) is int and seed >= 0 for seed in seeds)
        or not 1 <= ppo["updates_per_cell"]
        or ppo["updates"] != len(training) * ppo["updates_per_cell"]
        or ppo["updates"] >= 9000
        or len(training) >= 1000
        or rollout_seed < 1_000_000
    ):
        raise ValueError("Invalid training levels, seeds or rollout budget")
    return plan, [available[name] for name in training]


def read_candidate(args, fixed_identity):
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    expected = {
        "schema": SCHEMA,
        "plan_sha256": digest(args.experiment),
        "curriculum_sha256": fixed_identity["curriculum_sha256"],
        "source_sha256": fixed_identity["checkpoint_sha256"],
    }
    if (
        any(saved.get(k) != v for k, v in expected.items())
        or saved.get("arm") not in BASES
        or saved.get("phase") not in ("bc", "candidate")
        or saved.get("smoke") != args.smoke
    ):
        raise ValueError(
            "The candidate does not match these inputs or the smoke-run flag"
        )
    return saved


def fixed_reference(args, level, seed, count, identity):
    path = args.fixed_dir / "rounds" / level["id"] / f"{seed}.json"
    if not path.exists():
        raise FileNotFoundError(f"Run the fixed-controller shard first. Missing {path}")
    record = read_json(path)
    verify_round(record, level, seed, count, identity)
    return record


def candidate_path(args, level, seed):
    return args.out / "rounds" / level["id"] / f"{seed}.json"


def candidate_rows(record, identity, level, seed, count):
    if (
        record["identity"] != identity
        or record["level"] != level
        or [(r["seed"], r["slot"]) for r in record["episodes"]]
        != [(seed, slot) for slot in range(count)]
    ):
        raise ValueError(
            f"Incompatible candidate result for {level['id']}, seed {seed}"
        )
    return record["episodes"]


@torch.inference_mode()
def run_candidate(args, routes, policy, levels, seeds, count, identity):
    shard, nshards = map(int, args.shard.split("/"))
    if not 1 <= shard <= nshards:
        raise ValueError("Shard must be k/n with 1 <= k <= n")
    for seed in seeds:
        for level in levels[shard - 1 :: nshards]:
            path = candidate_path(args, level, seed)
            if path.exists():
                candidate_rows(read_json(path), identity, level, seed, count)
                continue
            fixed_reference(args, level, seed, count, identity["fixed"])
            env = routes.course.environment(
                level["number"] - 1, count, seed, holdout=True
            )
            for _ in range(env.steps):
                env.step(policy.action(env))
                if not env.active.any():
                    break
            rows = [
                {**r, "seed": seed, "slot": slot} for slot, r in enumerate(env.cases())
            ]
            path.parent.mkdir(exist_ok=True, parents=True)
            write_json(path, {"identity": identity, "level": level, "episodes": rows})
            print(
                seed,
                level["id"],
                sum(r["success"] for r in rows),
                "/",
                count,
                flush=True,
            )


def summarize(args, levels, seeds, count, identity, plan, training):
    course = plan["evaluation"]["independent_holdout"]
    accept = course["acceptance"]
    reference_count = len(course["seeds"]) * course["episodes_per_seed_per_level"]
    level_count = len(seeds) * count
    base = identity["base"]
    training_ids = {level["id"] for level in training}
    levels_summary = {}
    for level in levels:
        own, baseline, original = [], [], []
        for seed in seeds:
            fixed = fixed_reference(args, level, seed, count, identity["fixed"])
            own.extend(
                candidate_rows(
                    read_json(candidate_path(args, level, seed)),
                    identity,
                    level,
                    seed,
                    count,
                )
            )
            baseline.extend(fixed["methods"][base]["episodes"])
            original.extend(fixed["methods"]["original_pd"]["episodes"])
        horizon = fixed["horizon_s"]
        stats = metric_report(own, horizon)
        base_stats = metric_report(baseline, horizon)
        original_stats = metric_report(original, horizon)
        path_error = "median_path_error_p95_m"
        vs_base = paired(own, baseline)
        vs_original = paired(own, original)
        levels_summary[level["id"]] = {
            **level,
            "training_level": level["id"] in training_ids,
            "candidate": stats,
            "base": base_stats,
            "original_pd": original_stats,
            "vs_base": vs_base,
            "vs_original_pd": vs_original,
            "successes_by_seed": {
                s: sum(r["success"] for r in own if r["seed"] == s) for s in seeds
            },
            "meets_course_pass_criteria": (
                stats["successes"] * reference_count
                >= accept["minimum_successes_per_level"] * level_count
                and stats["boundary_exits"] <= accept["max_boundary_exits"]
                and stats["spacing_safety_stops"] <= accept["max_spacing_safety_stops"]
            ),
            "within_course_pd_regression_limits": (
                (original_stats["successes"] - stats["successes"]) * reference_count
                <= accept["max_extra_old_course_failures_per_128_episodes"]
                * level_count
                and stats.get(path_error, 0.0) - original_stats.get(path_error, 0.0)
                <= accept["max_old_course_median_episode_p95_increase_m"] + 1e-9
            ),
        }
    totals = {}
    for scope in ("all", "training_level", "heldout_level"):
        selected = [
            x
            for x in levels_summary.values()
            if scope == "all" or x["training_level"] == (scope == "training_level")
        ]
        totals[scope] = {
            "levels": len(selected),
            "levels_passing": sum(x["meets_course_pass_criteria"] for x in selected),
            "levels_within_course_pd_regression_limits": sum(
                x["within_course_pd_regression_limits"] for x in selected
            ),
            "episodes": level_count * len(selected),
            **{
                f"{method}_successes": sum(x[method]["successes"] for x in selected)
                for method in ("candidate", "base", "original_pd")
            },
        }
    write_json(
        args.out / f"summary_{args.split}.json",
        {
            "identity": identity,
            "split": args.split,
            "seeds": seeds,
            "episodes_per_level": level_count,
            "totals": totals,
            "levels": levels_summary,
        },
    )
    print(totals, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("train", "evaluate", "summarize"))
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--config", type=Path, default=CONFIG)
    cli.add_argument("--experiment", type=Path, default=EXPERIMENT)
    cli.add_argument("--fixed-experiment", type=Path, default=FIXED_EXPERIMENT)
    cli.add_argument("--fixed-dir", type=Path)
    cli.add_argument("--arm", choices=tuple(BASES))
    cli.add_argument("--seed", type=int, default=71)
    cli.add_argument("--fit-device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument(
        "--split", choices=("pilot", "standard", "extended"), default="standard"
    )
    cli.add_argument("--shard", default="1/1")
    cli.add_argument("--level", action="append")
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    if args.action == "train":
        if not args.arm:
            cli.error("train requires --arm")
        if args.fit_device == "cuda" and not torch.cuda.is_available():
            cli.error(
                "--fit-device cuda requires CUDA-enabled PyTorch and a visible NVIDIA GPU"
            )
    elif not args.checkpoint or not args.fixed_dir:
        cli.error("evaluate and summarize require --checkpoint and --fixed-dir")

    sys.path.insert(0, str(REPO))
    from cooperative_residual_ppo import ResidualPolicy
    import cooperative_residual_ppo as residual

    torch.set_num_threads(1)
    fixed_args = SimpleNamespace(
        experiment=args.fixed_experiment,
        config=args.config,
        source=args.source,
        split=args.split,
    )
    fixed_config, curriculum, controls, fixed_identity = study_inputs(fixed_args)
    levels = catalog(curriculum)
    plan, training = load_plan(args, levels)
    if args.level:
        if set(args.level) - {level["id"] for level in levels}:
            cli.error("Unknown --level")
        if args.action == "train":
            cli.error("Training levels come from --experiment")
        levels = [level for level in levels if level["id"] in args.level]

    if args.action != "train":
        saved = read_candidate(args, fixed_identity)
        seeds = fixed_config["seeds"][: fixed_config["splits"][args.split]]
        count = fixed_config["episodes_per_seed"]
        identity = {
            "fixed": fixed_identity,
            "checkpoint_sha256": digest(args.checkpoint),
            "experiment_sha256": digest(args.experiment),
            "runner_sha256": digest(Path(__file__)),
            "base": BASES[saved["arm"]],
            "seed": saved["seed"],
            "phase": saved["phase"],
            "smoke": args.smoke,
        }
        if args.action == "summarize":
            summarize(args, levels, seeds, count, identity, curriculum, training)
            return

    source = torch.load(args.source, map_location="cpu", weights_only=True)
    if not source.get("action_context") or source.get("observation_dim") != 28:
        raise ValueError("Expected the 28-feature action-context checkpoint")
    with TemporaryDirectory(prefix="cooperative-full-course-residual-") as temp:
        sys.path.insert(0, str(prepare_runner(Path(temp)).parent))
        import cooperative_curriculum as api

        options = SimpleNamespace(
            repo=REPO,
            config=args.config,
            reference=None,
            fit_device="cpu",
            action_context=True,
        )
        course = api.Curriculum(options, evaluation_checkpoint=source)
        plan["training"][
            "horizon_s"
        ] = None  # Native durations are read by TrainingRoutes.
        routes = TrainingRoutes(course, api, plan, controls)
        if args.action == "train":
            train(
                args,
                routes,
                source,
                residual,
                policy_factory=policy_for,
                cell_factory=lambda plan, arm: training,
                schema=SCHEMA,
            )
            return
        policy = policy_for(routes, ResidualPolicy, saved["arm"], source)
        policy.model.load_state_dict(saved["model"])
        policy.model.eval()
        run_candidate(args, routes, policy, levels, seeds, count, identity)


if __name__ == "__main__":
    main()
