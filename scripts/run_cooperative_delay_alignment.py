"""Evaluate timestamp-aware controllers on preplanned simulated flight routes."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from continue_cooperative_v2 import digest, read_json, write_json
from evaluate_cooperative_v2_entry import paired_comparison
from run_cooperative_speed_transfer import (
    EXPERIMENT as BASE_EXPERIMENT,
    ScheduledRoutes,
    score,
    train,
    training_cells,
)
from run_cooperative_v2 import CONFIG, REPO, prepare_runner


EXPERIMENT = REPO / "configs/cooperative_ablations/08_delay_alignment.json"
SCHEMA = "cooperative-delay-alignment-candidate-v1"
ARMS = ("raw_residual", "aligned_residual")


def make_cases(settings):
    scenarios = {}
    for case in settings["cases"]:
        if case["id"] in scenarios:
            raise ValueError("Duplicate evaluation case")
        values = {key: value for key, value in case.items() if key != "same_as"}
        original = scenarios[case["same_as"]] if "same_as" in case else {}
        scenarios[case["id"]] = {**original, **values, "delay": "none"}
    return list(scenarios.values())


def load_plan(path, split):
    study = read_json(path)
    if study.get("schema") != "cooperative-delay-alignment-v1" or study.get(
        "base_experiment_sha256"
    ) != digest(BASE_EXPERIMENT):
        raise ValueError("The delay plan must match its declared base experiment")
    base = read_json(BASE_EXPERIMENT)
    evaluation = study["evaluation"]
    dev = evaluation["development_seeds"]
    confirm = evaluation["confirmation_seeds"]
    reserved = set(base["training"]["seeds"]) | set(base["evaluation"]["seeds"])
    if (
        len(dev) < 2
        or len(confirm) < 2
        or len(set(dev + confirm)) != len(dev + confirm)
        or (set(dev + confirm) & reserved)
        or study["timestamp_feature_scale_ms"] <= 0
    ):
        raise ValueError("The development and confirmation seeds must be disjoint")
    base["training"]["rollout_seed"] = study["ppo_rollout_seed"]
    base["evaluation"] = {
        "seeds": evaluation[f"{split}_seeds"],
        "episodes_per_seed": evaluation["episodes_per_seed"],
        "horizon_s": evaluation["horizon_s"],
        "cases": make_cases(evaluation),
    }
    return study, base


def delay_ticks(case, steps, count, dt, seed, maximum_ms):
    period_ms = round(dt * 1000)
    ages = case["ages_ms"]
    if not ages or any(
        type(age) is not int or age < 0 or age > maximum_ms or age % period_ms
        for age in ages
    ):
        raise ValueError(
            "Sensor ages must be on the policy time grid and inside the study envelope"
        )
    mode = case["delay_mode"]
    if mode not in ("fixed", "episode", "block") or (
        mode == "fixed" and len(ages) != 1
    ):
        raise ValueError("Invalid sensor age schedule")
    block = round(case["block_s"] / dt) if mode == "block" else steps + 1
    if block < 1:
        raise ValueError("The delay block size must cover at least one decision")
    tick = torch.arange(steps + 1)[:, None]
    rng = torch.Generator().manual_seed(seed + 580183)
    requested = torch.tensor(ages, dtype=torch.long) // period_ms
    indices = torch.randint(len(ages), (steps // block + 1, count), generator=rng)
    requested = requested[indices][tick[:, 0] // block]
    # A newly delivered sensor frame never replaces one with a newer timestamp.
    latest_sample_tick = (tick - requested).clamp_min(0).cummax(dim=0).values
    return tick - latest_sample_tick


def timestamp_bias_seconds(case, sample_tick, steps):
    initial_ms = case.get("timestamp_bias_ms", 0)
    final_ms = case.get("timestamp_bias_end_ms", initial_ms)
    if initial_ms == final_ms:
        return initial_ms / 1000.0
    fraction = (sample_tick / steps).clamp(0, 1)
    return (initial_ms + fraction * (final_ms - initial_ms)) / 1000.0


class TimestampedRoutes(ScheduledRoutes):
    def __init__(self, course, api, plan, study):
        super().__init__(course, api, plan)
        self.study = study

    def make_batch(self, plan, stage, level, case, count, seed):
        maximum = self.study["maximum_sensor_delay_ms"]

        class TimestampedBatch(self.api.CourseBatch):
            def __init__(env):
                env.age_schedule = None
                super().__init__(
                    self.course.cfg,
                    self.profile,
                    plan,
                    stage,
                    level,
                    count,
                    seed,
                    False,
                )
                env.age_schedule = delay_ticks(
                    case, env.steps, env.n, env.dt, seed, maximum
                )
                buffers = int(env.age_schedule.max()) + 1
                env.readings = env.readings[:1].repeat(buffers, 1, 1)
                env.set_timestamp()

            def set_timestamp(env):
                env.delays = env.age_schedule[env.clock]
                bias = timestamp_bias_seconds(case, env.clock - env.delays, env.steps)
                env.signed_reported_age_s = env.delays * env.dt + bias
                env.reported_age_s = env.signed_reported_age_s.clamp_min(0.0)

            def update_observation(env):
                if env.age_schedule is not None:
                    env.set_timestamp()
                super().update_observation()

        return TimestampedBatch()


def aligned_command(env, fixed, compensate=False):
    delayed_position_error = env.observation[:, :3] * 2
    velocity_error = env.observation[:, 3:6] * 2
    observed_velocity = env.vel[env.clock] - velocity_error
    position_error = (
        delayed_position_error - env.reported_age_s[:, None] * observed_velocity
    )
    acceleration = (
        env.acc[env.clock] + fixed.KP * position_error + fixed.KD * velocity_error
    )
    if compensate:
        wind = env.wind[min(env.clock, env.steps - 1)]
        airflow = observed_velocity - wind
        drag = env.vehicle.drag[:, None] * airflow * airflow.norm(dim=1)[:, None]
        nominal = (
            env.plant.cfg["physics"]["drag"]
            * observed_velocity
            * observed_velocity.norm(dim=1)[:, None]
        )
        acceleration = acceleration + drag - nominal
    return (
        (observed_velocity + acceleration / env.profile["velocity_gain"]) / env.scale
    ).clamp(-0.99, 0.99)


def delay_policy(routes, base, arm, source):
    class DelayResidual(base):
        def observe(self, env):
            observation = routes.course.encode_observation(env.observation, env)
            age = env.reported_age_s[:, None] * (
                1000 / routes.study["timestamp_feature_scale_ms"]
            )
            return torch.cat((observation, age), dim=1)

        def baseline(self, env):
            if arm == "aligned_residual":
                return aligned_command(env, routes.api.fixed)
            return env.teacher()

        def training_teacher(self, env):
            return aligned_command(env, routes.api.fixed, compensate=True)

    return DelayResidual(
        routes.course, routes.plan["ppo"], routes.course.observation_dim + 1
    )


def train_residual(args, routes, source, residual):
    def cells(plan, arm):
        base = training_cells(plan, "joint_residual")
        overrides = routes.study["training_conditions"]
        if len(base) != len(overrides):
            raise ValueError(
                "Delay residual training must preserve the base number of cells"
            )
        return [
            {**cell, **condition, "delay": "none"}
            for cell, condition in zip(base, overrides)
        ]

    train(
        args,
        routes,
        source,
        residual,
        policy_factory=delay_policy,
        cell_factory=cells,
        schema=SCHEMA,
    )


def evaluate(args, routes, source, residual):
    cases = [
        case
        for case in routes.plan["evaluation"]["cases"]
        if args.case in (None, case["id"])
    ]
    if not cases:
        raise ValueError(f"Unrecognised delay scenario: {args.case}")
    controllers = {
        "raw_pd": lambda env: env.teacher(),
        "aligned_pd": lambda env: aligned_command(env, routes.api.fixed),
    }
    contract = {
        "schema": SCHEMA,
        "plan_sha256": digest(args.experiment),
        "curriculum_sha256": digest(args.config),
        "source_sha256": digest(args.source),
        "smoke": args.smoke,
    }
    identities = {}
    for path in args.checkpoints:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (
            any(state.get(key) != value for key, value in contract.items())
            or state.get("arm") not in ARMS
        ):
            raise ValueError(f"Incompatible delay-study checkpoint: {path}")
        name = f"{state['arm']}_{state['seed']}_{state['phase']}"
        if name in controllers:
            raise ValueError(f"Duplicated evaluation controller: {name}")
        policy = delay_policy(routes, residual.ResidualPolicy, state["arm"], source)
        policy.model.load_state_dict(state["model"])
        policy.model.eval()
        controllers[name] = policy.action
        identities[name] = {
            "checkpoint_sha256": digest(path),
            "fit_device": state["fit_device"],
        }

    args.out.mkdir(parents=True, exist_ok=False)
    write_json(
        args.out / "launch.json",
        {
            **contract,
            "evaluation_split": args.split,
            "evaluation_seeds": routes.plan["evaluation"]["seeds"],
            "cases": cases,
            "checkpoints": identities,
        },
    )
    report = {}
    for case in cases:
        records = {}
        for name, action in controllers.items():
            metrics, rows = score(routes, case, action, args.smoke)
            records[name] = {"metrics": metrics, "episodes": rows}
            print(
                f"EVAL {case['id']} {name} {metrics['successes']}/{metrics['episodes']}",
                flush=True,
            )
        raw = records["raw_pd"]["episodes"]
        aligned = records["aligned_pd"]["episodes"]
        for name, result in records.items():
            if name != "raw_pd":
                result["paired_vs_raw_pd"] = paired_comparison(result["episodes"], raw)
            if name not in ("raw_pd", "aligned_pd"):
                result["paired_vs_aligned_pd"] = paired_comparison(
                    result["episodes"], aligned
                )
        report[case["id"]] = records
        write_json(args.out / "comparison.json", report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--config", type=Path, default=CONFIG)
    cli.add_argument("--experiment", type=Path, default=EXPERIMENT)
    modes = cli.add_subparsers(dest="mode", required=True)
    fit = modes.add_parser("train")
    fit.add_argument("--arm", choices=ARMS, required=True)
    fit.add_argument("--seed", type=int, default=71)
    fit.add_argument("--fit-device", choices=("cpu", "cuda"), default="cpu")
    tests = modes.add_parser("evaluate")
    tests.add_argument(
        "--split", choices=("development", "confirmation"), default="development"
    )
    tests.add_argument("--case")
    tests.add_argument("--checkpoints", type=Path, nargs="*", default=[])
    for mode in (fit, tests):
        mode.add_argument("--out", type=Path, required=True)
        mode.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    if (
        args.mode == "train"
        and args.fit_device == "cuda"
        and not torch.cuda.is_available()
    ):
        cli.error(
            "--fit-device cuda requires CUDA-enabled PyTorch and a visible NVIDIA GPU"
        )

    sys.path.insert(0, str(REPO))
    import cooperative_residual_ppo as residual

    torch.set_num_threads(1)
    source = torch.load(args.source, map_location="cpu", weights_only=True)
    if not source.get("action_context") or source.get("observation_dim") != 28:
        raise ValueError("Expected a 28-feature source with action context")
    study, plan = load_plan(args.experiment, getattr(args, "split", "development"))
    with TemporaryDirectory(prefix="cooperative-delay-alignment-") as directory:
        runner = prepare_runner(Path(directory))
        sys.path.insert(0, str(runner.parent))
        import cooperative_curriculum as api

        options = SimpleNamespace(
            repo=REPO,
            config=args.config,
            reference=None,
            fit_device="cpu",
            action_context=True,
        )
        course = api.Curriculum(options, evaluation_checkpoint=source)
        routes = TimestampedRoutes(course, api, plan, study)
        (train_residual if args.mode == "train" else evaluate)(
            args, routes, source, residual
        )


if __name__ == "__main__":
    main()
