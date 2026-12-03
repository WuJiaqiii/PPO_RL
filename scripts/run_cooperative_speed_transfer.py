"""Train and compare controllers on a family of preplanned simulated flight routes."""

import argparse
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import torch

from continue_cooperative_v2 import digest, read_json, write_json
from evaluate_cooperative_v2_entry import paired_comparison
from run_cooperative_v2 import CONFIG, REPO, prepare_runner


EXPERIMENT = REPO / "configs/cooperative_ablations/06_cross_speed_transfer.json"
SUPPLEMENT = REPO / "configs/cooperative_ablations/07_cross_speed_parallel.json"
DISTURBED_ARM = "disturbed_joint_residual"
ARMS = (
    "narrow_full",
    "joint_full",
    "narrow_residual",
    "joint_residual",
    "narrow_full_adapted",
    "joint_full_adapted",
    DISTURBED_ARM,
)
DEFAULT_BEND_RADII = (240.0, 340.0)
CURVE_AUDIT_CASES = ("curve_24_fixed_radius", "curve_24_matched_load")


def validate_plan(plan, course):
    train, evaluation, ppo = (plan[name] for name in ("training", "evaluation", "ppo"))
    names = [case["id"] for case in evaluation["cases"]]
    if (
        plan["schema"] != "cooperative-cross-speed-transfer-v1"
        or len(set(names)) != len(names)
        or not names
        or set(train["seeds"]) & set(evaluation["seeds"])
        or not train["training_templates"]
        or not train["joint_bands_mps"]
        or ppo["updates_per_cell"] < 1
        or ppo["updates"]
        != ppo["updates_per_cell"]
        * len(train["joint_bands_mps"])
        * len(train["training_templates"])
        or min(
            train["bc_episodes_per_cell"],
            train["bc_decisions_per_cell"],
            train["bc_updates"],
            train["bc_batch_size"],
            ppo["parallel_envs"],
            ppo["rollout_decisions"],
            evaluation["episodes_per_seed"],
        )
        < 1
    ):
        raise ValueError("Invalid study plan, seed split, or training budget")
    max_scale = plan["action_scale_horizontal_mps"]
    bands = [train["narrow_band_mps"], *train["joint_bands_mps"]]
    bands.extend(case["speed_band_mps"] for case in evaluation["cases"])
    if any(not 0 < lo <= hi < max_scale for lo, hi in bands):
        raise ValueError("Requested speeds must fit inside the common action scale")
    gap_lo, gap_hi = train["heldout_speed_gap_mps"]
    amplitude = train["speed_variation_amplitude_mps"]
    if (
        amplitude < 0
        or gap_lo >= gap_hi
        or any(
            hi + amplitude > gap_lo and lo - amplitude < gap_hi
            for lo, hi in (train["narrow_band_mps"], *train["joint_bands_mps"])
        )
    ):
        raise ValueError("The reserved speed band overlaps training routes")
    stage, level = next(
        (stage, level)
        for stage, level in course.levels
        if level["id"] == "speed_straight_175"
    )
    return stage, level


def training_cells(plan, arm):
    train = plan["training"]
    bands = train["joint_bands_mps"]
    if arm.startswith("narrow_"):
        bands = [train["narrow_band_mps"]] * len(bands)
    cells = [
        {**template, "speed_band_mps": band}
        for band in bands
        for template in train["training_templates"]
    ]
    if arm == DISTURBED_ARM:
        overrides = load_supplement()["disturbed_training_conditions"]
        if len(overrides) != len(cells):
            raise ValueError(
                "The disturbed arm must preserve the number of training cells"
            )
        cells = [
            {**cell, "wind": condition["wind"], "delay": condition["delay"]}
            for cell, condition in zip(cells, overrides)
        ]
    return cells


def load_supplement():
    plan = read_json(SUPPLEMENT)
    if plan.get("schema") != "cooperative-cross-speed-parallel-v1":
        raise ValueError("Unsupported supplemental speed suite")
    return plan


def supplemental_cases(plan, group):
    settings = plan["groups"][group]
    horizon = settings["horizon_s"]
    if group == "endurance":
        return [
            {**case, "horizon_s": horizon, "drift_window_s": settings["drift_window_s"]}
            for case in settings["cases"]
        ]
    cases = []
    for speed in settings["speeds_mps"]:
        for wind, delay in ((False, False), (True, False), (False, True), (True, True)):
            factor = (
                ("both" if delay else "wind")
                if wind
                else ("delay" if delay else "clean")
            )
            cases.append(
                {
                    "id": f"factor_{round(speed * 10):03d}_{factor}",
                    "speed_band_mps": [speed, speed],
                    "pattern": "straight_level",
                    "wind": "light" if wind else "calm",
                    "delay": "speed_light" if delay else "none",
                    "delay_ms": settings["delay_ms"] if delay else 0,
                    "factor": factor,
                    "horizon_s": horizon,
                }
            )
    return cases


class ScheduledRoutes:
    def __init__(self, course, api, plan):
        self.course, self.api, self.plan = course, api, plan
        self.stage, self.level = validate_plan(plan, course)
        scale = plan["action_scale_horizontal_mps"]
        self.profile = dict(
            course.profile,
            velocity_scale=[scale, scale, course.profile["velocity_scale"][2]],
        )
        anchors = sorted(
            (route["cruise_speed_mps"][0], route["horizontal_velocity_scale_mps"])
            for name, route in self.stage["moving_reference_profiles"].items()
            if name.startswith("speed_straight_")
        )
        if len(anchors) < 2:
            raise ValueError(
                "The course must define at least two straight-route scales"
            )
        self.source_speeds, self.source_scales = torch.tensor(anchors).T.contiguous()

    def source_action_scale(self, speed, vertical_scale):
        speed = speed.contiguous().clamp(self.source_speeds[0], self.source_speeds[-1])
        upper = torch.searchsorted(self.source_speeds, speed).clamp_min(1)
        lower = upper - 1
        fraction = (speed - self.source_speeds[lower]) / (
            self.source_speeds[upper] - self.source_speeds[lower]
        )
        scale = torch.lerp(
            self.source_scales[lower], self.source_scales[upper], fraction
        )
        return torch.stack(
            (scale, scale, torch.full_like(scale, vertical_scale)), dim=1
        )

    def environment(self, case, horizon, count, seed):
        route = {
            "horizon_s": horizon,
            "pattern": case["pattern"],
            "cruise_speed_mps": case["speed_band_mps"],
            "speed_variation_amplitude_mps": case.get(
                "speed_variation_amplitude_mps",
                self.plan["training"]["speed_variation_amplitude_mps"],
            ),
            "bend_radius_m": case.get("bend_radius_m", DEFAULT_BEND_RADII),
            "bend_angle_deg": [12.0, 22.0],
        }
        stage = dict(self.stage, moving_reference_profiles={"transfer": route})
        level = dict(
            self.level,
            reference_profile="transfer",
            wind=case["wind"],
            sensor_delay=case["delay"],
        )
        plan = self.course.plan
        if "delay_ms" in case:
            delay_ms = case["delay_ms"]
            step_ms = round(1000 * plan["simulation"]["policy_step_s"])
            if type(delay_ms) is not int or delay_ms < 0 or delay_ms % step_ms:
                raise ValueError(
                    "Fixed delay must be a nonnegative multiple of the policy step"
                )
            delay_model = plan["sensor_delay_model"]
            profiles = dict(
                delay_model["profiles_ms"], supplement_fixed_delay=[delay_ms]
            )
            plan = dict(
                plan, sensor_delay_model=dict(delay_model, profiles_ms=profiles)
            )
            level["sensor_delay"] = "supplement_fixed_delay"
        env = self.make_batch(plan, stage, level, case, count, seed)
        low, high = case["speed_band_mps"]
        speed = (
            env.vel[0].norm(dim=1) if low != high else env.vel.new_full((count,), low)
        )
        env.source_action_scale = self.source_action_scale(
            speed, self.profile["velocity_scale"][2]
        )
        return env

    def make_batch(self, plan, stage, level, case, count, seed):
        return self.api.CourseBatch(
            self.course.cfg,
            self.profile,
            plan,
            stage,
            level,
            count,
            seed,
            False,
        )


def policy_for(routes, base, arm, source):
    has_residual = arm.endswith("_residual")
    uses_adapter = arm.endswith("_adapted")

    class TransferPolicy(base):
        def observe(self, env):
            scales = (
                SimpleNamespace(scale=env.source_action_scale) if uses_adapter else env
            )
            return routes.course.encode_observation(env.observation, scales)

        def command(self, env, action):
            if has_residual:
                return super().command(env, action)
            if uses_adapter:
                action = action * env.source_action_scale / env.scale
            return action.clamp(-0.99, 0.99)

        def charged_correction(self, env, action, command):
            return (command - env.teacher()) * env.scale

        def label(self, env, teacher, nominal):
            if not has_residual:
                if uses_adapter:
                    teacher = (teacher * env.scale / env.source_action_scale).clamp(
                        -0.99, 0.99
                    )
                return teacher
            return super().label(env, teacher, nominal)

    settings = dict(routes.plan["ppo"])
    if not has_residual:
        settings["initial_std"] = settings["full_initial_std"]
        settings["actor_lr"] = settings["full_actor_lr"]
    policy = TransferPolicy(routes.course, settings, routes.course.observation_dim)
    if not has_residual:
        prefix = "actor."
        weights = {
            key[len(prefix) :]: val
            for key, val in source["model"].items()
            if key.startswith(prefix)
        }
        policy.model.actor.load_state_dict(weights)
    return policy


@torch.no_grad()
def demonstrations(policy, env, decisions):
    states, labels = [], []
    for tick in range(min(decisions, env.steps)):
        teacher = policy.training_teacher(env)
        if tick % 4 == 0:
            states.append(policy.observe(env)[env.active])
            labels.append(policy.label(env, teacher, policy.baseline(env))[env.active])
        env.step(teacher)
        if not env.active.any():
            break
    return torch.cat(states), torch.cat(labels)


def separate_fit_model(rollout_model, observation_dim, device):
    if device.type == "cpu":
        return rollout_model
    # Keep the sampler and its CPU RNG on the original path.
    with torch.random.fork_rng(devices=[]):
        model = type(rollout_model)(
            observation_dim, observation_dim, rollout_model.config, device=device
        )
    model.load_state_dict(rollout_model.state_dict())
    return model


def train(
    args,
    routes,
    source,
    residual,
    *,
    policy_factory=policy_for,
    cell_factory=training_cells,
    schema="cooperative-speed-transfer-candidate-v1",
):
    plan = routes.plan
    train_cfg, settings = plan["training"], plan["ppo"]
    if args.seed not in train_cfg["seeds"]:
        raise ValueError("Training seed is outside the declared protocol")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    policy = policy_factory(routes, residual.ResidualPolicy, args.arm, source)
    fit_model = separate_fit_model(
        policy.model, policy.observation_dim, torch.device(args.fit_device)
    )
    fit_device = fit_model.device
    using_cuda = fit_device.type == "cuda"
    if using_cuda:
        torch.cuda.reset_peak_memory_stats(fit_device)

    def sync_rollout_model():
        if using_cuda:
            policy.model.load_state_dict(fit_model.state_dict())

    cells = cell_factory(plan, args.arm)
    first_seed = train_cfg["rollout_seed"] + args.seed * 10000
    snapshot = {
        "schema": schema,
        "arm": args.arm,
        "seed": args.seed,
        "plan_sha256": digest(args.experiment),
        "curriculum_sha256": digest(args.config),
        "source_sha256": digest(args.source),
        "smoke": args.smoke,
        "fit_device": str(fit_device),
    }
    if args.arm == DISTURBED_ARM:
        snapshot["supplement_sha256"] = digest(SUPPLEMENT)

    def save(name):
        routes.api.fixed.archive(
            args.out / f"{name}.pt",
            {
                **snapshot,
                "phase": name,
                "model": policy.model.state_dict(),
            },
        )

    manifest = {**snapshot, "training_cells": cells, "physics_device": "cpu"}
    if using_cuda:
        manifest["cuda_device_name"] = torch.cuda.get_device_name(fit_device)
    write_json(args.out / "launch.json", manifest)
    print(f"FIT {fit_device} | simulator cpu", flush=True)
    chunks = []
    n = 4 if args.smoke else train_cfg["bc_episodes_per_cell"]
    collection_started = perf_counter()
    for i, case in enumerate(cells[:1] if args.smoke else cells):
        env = routes.environment(case, train_cfg["horizon_s"], n, first_seed + i)
        if args.arm.endswith("_residual"):
            torch.testing.assert_close(
                policy.action(env), policy.baseline(env), atol=0, rtol=0
            )
        chunks.append(
            demonstrations(
                policy,
                env,
                12 if args.smoke else train_cfg["bc_decisions_per_cell"],
            )
        )
        print(
            f"BC data arm={args.arm} seed={args.seed} cell={i + 1} rows={len(chunks[-1][0])}",
            flush=True,
        )
    states, labels = routes.api.fixed.dataset(*chunks)
    profile = dict(routes.profile, bc_batch_size=train_cfg["bc_batch_size"])
    fit_started = perf_counter()
    stats = routes.api.fixed.fit_imitation(
        fit_model,
        states.to(fit_device),
        labels.to(fit_device),
        profile,
        1 if args.smoke else train_cfg["bc_updates"],
    )
    sync_rollout_model()
    history = {
        "bc": {
            **stats,
            "samples": len(states),
            "collection_seconds": round(fit_started - collection_started, 3),
            "fit_seconds": round(perf_counter() - fit_started, 3),
        },
        "ppo": [],
    }
    save("bc")
    write_json(args.out / "training.json", history)
    env = None
    for i in range(1 if args.smoke else settings["updates"]):
        collection_started = perf_counter()
        cell_index = i // settings["updates_per_cell"]
        if (
            env is None
            or i % settings["updates_per_cell"] == 0
            or env.clock == env.steps
            or not env.active.any()
        ):
            env = routes.environment(
                cells[cell_index],
                train_cfg["horizon_s"],
                4 if args.smoke else settings["parallel_envs"],
                first_seed + 1000 + i,
            )
        batch, terminals = residual.collect_segment(
            policy,
            env,
            settings,
            12 if args.smoke else settings["rollout_decisions"],
        )
        fit_started = perf_counter()
        stats = fit_model.update(batch)
        if any(not parameter.isfinite().all() for parameter in fit_model.parameters()):
            raise FloatingPointError("PPO produced nonfinite parameters")
        sync_rollout_model()
        history["ppo"].append(
            {
                "update": i + 1,
                "training_cell": cell_index + 1,
                "transitions": len(batch.obs),
                "terminal_episodes": terminals,
                "collection_seconds": round(fit_started - collection_started, 3),
                "fit_seconds": round(perf_counter() - fit_started, 3),
                **stats,
            }
        )
        write_json(args.out / "training.json", history)
        print(
            f"PPO arm={args.arm} seed={args.seed} update={i + 1} rows={len(batch.obs)}",
            flush=True,
        )
    if using_cuda:
        history["peak_cuda_allocated_mib"] = round(
            torch.cuda.max_memory_allocated(fit_device) / (1024**2), 2
        )
        write_json(args.out / "training.json", history)
    save("candidate")


def peak_reference_lateral_acceleration(env):
    velocity = env.vel[:, :, :2]
    direction = velocity / velocity.norm(dim=-1, keepdim=True).clamp_min(1e-7)
    acceleration = env.acc[:, :, :2]
    lateral = (
        acceleration - (acceleration * direction).sum(dim=-1, keepdim=True) * direction
    )
    return lateral.norm(dim=-1).amax(dim=0)


def drift_windows(env, seconds):
    steps = round(seconds / env.dt)
    score_steps = env.steps - env.warmup
    if steps < 1 or 2 * steps > score_steps:
        raise ValueError("The scored episode must fit both drift measurement windows")
    errors = torch.stack(env.errors_by_tick)
    result = {}
    for key, start in (
        ("early_window_p95_m", 0),
        ("late_window_p95_m", score_steps - steps),
    ):
        window = errors[start : start + steps]
        if len(window) == steps:
            value = torch.quantile(window, 0.95, dim=0)
            result[key] = [float(x) if torch.isfinite(x) else None for x in value]
        else:
            result[key] = [None] * env.n
    return result


@torch.no_grad()
def score(routes, case, action, smoke, seeds=None):
    settings = routes.plan["evaluation"]
    seeds = settings["seeds"] if seeds is None else seeds
    rows = []
    horizon = 4.0 if smoke else case.get("horizon_s", settings["horizon_s"])
    for seed in seeds[:1] if smoke else seeds:
        n = 4 if smoke else settings["episodes_per_seed"]
        env = routes.environment(case, horizon, n, seed)
        reference_lateral = peak_reference_lateral_acceleration(env)
        ticks = torch.zeros(n, dtype=torch.long)
        raw_clips = torch.zeros_like(ticks)
        low_clips = torch.zeros_like(ticks)
        for _ in range(env.steps):
            active = env.active.clone()
            command = action(env)
            env.step(command)
            ticks += active
            raw_clips += active & (command.abs().amax(dim=1) >= 0.989)
            low_clips += active & (env.vehicle.last_action.abs().amax(dim=1) >= 0.995)
            if not env.active.any():
                break
        drift = {}
        if "drift_window_s" in case and not smoke and env.errors_by_tick:
            drift = drift_windows(env, case["drift_window_s"])
        for slot, metrics in enumerate(env.cases()):
            count = max(1, int(ticks[slot]))
            rows.append(
                {
                    **metrics,
                    "seed": seed,
                    "slot": slot,
                    "velocity_command_saturation_fraction": int(raw_clips[slot])
                    / count,
                    "ctbr_command_saturation_fraction": int(low_clips[slot]) / count,
                    "peak_reference_lateral_mps2": float(reference_lateral[slot]),
                    **{key: values[slot] for key, values in drift.items()},
                }
            )
    summary = routes.api.report(rows, horizon)
    for key in (
        "velocity_command_saturation_fraction",
        "ctbr_command_saturation_fraction",
    ):
        summary[f"mean_{key}"] = sum(row[key] for row in rows) / len(rows)
    summary["median_peak_reference_lateral_mps2"] = median(
        row["peak_reference_lateral_mps2"] for row in rows
    )
    if "drift_window_s" in case and not smoke:
        differences = [
            row["late_window_p95_m"] - row["early_window_p95_m"]
            for row in rows
            if row.get("late_window_p95_m") is not None
            and row.get("early_window_p95_m") is not None
        ]
        summary["complete_drift_episodes"] = len(differences)
        summary["median_late_minus_early_p95_m"] = (
            median(differences) if differences else None
        )
    return summary, rows


def selected_cases(settings, name):
    if name is None:
        return settings["cases"]
    cases = {case["id"]: case for case in settings["cases"]}
    if name in cases:
        return [cases[name]]
    if name not in CURVE_AUDIT_CASES:
        raise ValueError(f"Unknown evaluation case: {name}")
    base = cases["held_two_bends_205"]
    speed = cases["within_range_24"]["speed_band_mps"]
    ratio = (speed[0] / base["speed_band_mps"][0]) ** 2
    if name == "curve_24_fixed_radius":
        ratio = 1.0
    return [
        {
            **base,
            "id": name,
            "speed_band_mps": speed,
            "bend_radius_m": [radius * ratio for radius in DEFAULT_BEND_RADII],
        }
    ]


def frozen_scale_audit(routes, source):
    actor = routes.course.new_policy(71)
    actor.load_state_dict(source["model"])
    actor.eval()

    def common(env):
        return routes.course.policy_action(actor, env)

    def native(env):
        if env.clock == 0:
            scale = env.source_action_scale[0]
            env.scale = scale
            env.profile = dict(env.profile, velocity_scale=scale.tolist())
        return common(env)

    return {"frozen_E_native": native, "frozen_E_common": common}


def evaluate(args, routes, source, residual):
    settings = routes.plan["evaluation"]
    if args.scenario_group:
        extra = load_supplement()
        settings = dict(
            settings,
            cases=supplemental_cases(extra, args.scenario_group),
            seeds=extra["evaluation_seeds"],
        )
    seeds = settings["seeds"] if args.eval_seeds is None else args.eval_seeds
    if (
        len(seeds) < 2
        or len(set(seeds)) != len(seeds)
        or min(seeds) < 0
        or set(seeds) & set(routes.plan["training"]["seeds"])
    ):
        raise ValueError("Evaluation requires at least two distinct non-training seeds")
    cases = selected_cases(settings, args.case)
    policies = {"pd": lambda env: env.teacher()}
    if args.compensated_pd:
        policies["compensated_pd"] = lambda env: env.teacher(compensate=True)
    if args.frozen_scale_audit:
        if args.case != "anchor_175":
            raise ValueError("--frozen-scale-audit requires --case anchor_175")
        policies.update(frozen_scale_audit(routes, source))
    identities = {}
    for path in args.checkpoints:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        expected = {
            "schema": "cooperative-speed-transfer-candidate-v1",
            "plan_sha256": digest(args.experiment),
            "curriculum_sha256": digest(args.config),
            "source_sha256": digest(args.source),
            "smoke": args.smoke,
        }
        if (
            any(saved.get(key) != value for key, value in expected.items())
            or saved["arm"] not in ARMS
        ):
            raise ValueError(f"Checkpoint does not match this experiment: {path}")
        if saved["arm"] == DISTURBED_ARM and saved.get("supplement_sha256") != digest(
            SUPPLEMENT
        ):
            raise ValueError(
                f"Disturbed checkpoint was trained with a different supplemental plan: {path}"
            )
        name = f"{saved['arm']}_{saved['seed']}_{saved['phase']}"
        if name in policies:
            raise ValueError(f"Duplicate evaluation method: {name}")
        policy = policy_for(routes, residual.ResidualPolicy, saved["arm"], source)
        policy.model.load_state_dict(saved["model"])
        policy.model.eval()
        policies[name] = policy.action
        identities[name] = {
            **expected,
            "checkpoint_sha256": digest(path),
            "fit_device": saved.get("fit_device"),
            "supplement_sha256": saved.get("supplement_sha256"),
        }

    args.out.mkdir(parents=True, exist_ok=False)
    write_json(
        args.out / "launch.json",
        {
            "smoke": args.smoke,
            "cases": cases,
            "checkpoints": identities,
            "evaluation_seeds": seeds,
            **(
                {"supplement_sha256": digest(SUPPLEMENT)} if args.scenario_group else {}
            ),
        },
    )
    report = {}
    for case in cases:
        results = {}
        nominal = None
        for name, action in policies.items():
            metrics, rows = score(routes, case, action, args.smoke, seeds)
            if name == "pd":
                nominal = rows
            comparison = (
                {}
                if name == "pd"
                else {"paired_vs_pd": paired_comparison(rows, nominal)}
            )
            results[name] = {"metrics": metrics, **comparison, "episodes": rows}
            print(
                f"EVAL {case['id']} {name} {metrics['successes']}/{metrics['episodes']}",
                flush=True,
            )
        report[case["id"]] = results
        write_json(args.out / "comparison.json", report)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=CONFIG)
    cli.add_argument("--experiment", type=Path, default=EXPERIMENT)
    cli.add_argument("--source", type=Path, required=True)
    mode = cli.add_subparsers(dest="mode", required=True)
    training = mode.add_parser("train")
    training.add_argument("--arm", choices=ARMS, required=True)
    training.add_argument("--seed", type=int, default=71)
    training.add_argument("--fit-device", choices=("cpu", "cuda"), default="cpu")
    testing = mode.add_parser("evaluate")
    testing.add_argument("--checkpoints", type=Path, nargs="*", default=[])
    testing.add_argument("--case")
    testing.add_argument("--scenario-group", choices=("wind_delay", "endurance"))
    testing.add_argument("--eval-seeds", type=int, nargs="+")
    testing.add_argument("--compensated-pd", action="store_true")
    testing.add_argument("--frozen-scale-audit", action="store_true")
    for sub in (training, testing):
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--smoke", action="store_true")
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
        raise ValueError("Expected a 28-feature action-context checkpoint")
    plan = read_json(args.experiment)
    with TemporaryDirectory(prefix="cooperative-speed-transfer-") as temp:
        runner = prepare_runner(Path(temp))
        sys.path.insert(0, str(runner.parent))
        import cooperative_curriculum as api

        opts = SimpleNamespace(
            repo=REPO,
            config=args.config,
            reference=None,
            fit_device="cpu",
            action_context=True,
        )
        course = api.Curriculum(opts, evaluation_checkpoint=source)
        routes = ScheduledRoutes(course, api, plan)
        (train if args.mode == "train" else evaluate)(args, routes, source, residual)


if __name__ == "__main__":
    main()
