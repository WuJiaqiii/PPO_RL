"""Run matched Course 19 handoff, timestamp alignment and launch-trim studies."""

import argparse
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
import math
from pathlib import Path
from statistics import mean
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import yaml

from pursuit_rl.artifacts.course19 import code_identity
from pursuit_rl.artifacts.io import file_sha256, read_json, write_json
from pursuit_rl.curriculum.controllers import baseline_for, observed_state, teacher_for
from pursuit_rl.curriculum.native_runtime import native_api
from pursuit_rl.curriculum.task_conditioned import CourseFactory, OBSERVATION_DIM
from pursuit_rl.evaluation.pairing import match_episode_rows
from pursuit_rl.learning.ppo import AsymmetricPPO
from pursuit_rl.training.task_conditioned import (
    DAggerReplay, cpu_state, fit_imitation, initial_state_hash, ppo_episode, summarize_rows,
)
from course19_followup_reporting import Progress, capture_log
from run_course19_diagnostics import add_trim, lock
from run_course19_generalization import canonical_digest, make_model, read_source

PRESET = Path(__file__).resolve().parents[1] / "configs/task_conditioned/19_followup.yaml"
ARMS = ("keep_adam", "reset_adam", "reset_adam_low_lr")
TEACHERS = ("route_pd", "aligned_route_pd")
STAGES = ("handoff", "alignment", "trim")
POSITION_TOLERANCE_M = 1.0
PRE_REPORTING_RUNNER = "bdcca1ec4449e3f0b03d62a1861f6d89544128aeb234ee01f1d325af0d89c5cb"


class TracedPPO(AsymmetricPPO):
    """Capture the first updated weights and the observed minibatch diagnostics."""
    def update(self, buffer):
        result = super().update(buffer)
        self.segments.append({key: result[key] for key in (
            "approx_kl", "clip_fraction", "early_stop", "actor_minibatches",
            "critic_minibatches", "explained_variance", "action_std",
        )})
        if self.first is None:
            self.first = snapshot(self)
        return result


def snapshot(model):
    return {"model": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
            "model_config": model.config}


def load_weights(path):
    raw = path.read_bytes()
    return torch.load(BytesIO(raw), map_location="cpu", weights_only=True), sha256(raw).hexdigest()


def save_weights(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(cpu_state(value), temp)
    temp.replace(path)


def load_prior(root, seed, source_digest, code):
    manifest = read_json(root / "manifest.json")
    if (manifest["smoke"] or manifest["source_checkpoint_sha256"] != source_digest
            or manifest["code"] != code or seed not in manifest["training_seeds"]):
        raise ValueError("Use the matching, full generalization run and its original source")
    base = root / f"seed_{seed}"
    warm, digest = load_weights(base / "dagger.pt")
    # The frozen evaluation records bind the phase checkpoint to the study.
    first_seed = manifest["protocol"]["evaluation"]["scenario_seeds"][0]
    cell = read_json(base / "evaluation" / "dagger" / "speed_straight_30" / f"{first_seed}.json")
    if cell["model_sha256"] != digest or cell["method"] != "student":
        raise ValueError("Shared DAgger checkpoint does not match the prior evaluation")
    return manifest, warm, digest


def validate(args, plan, factory, prior):
    courses = {course.name: course.index for course in factory.courses if course.family == "track"}
    settings = plan["presets"][args.preset].copy()
    for key in ("episodes_per_seed", "training_envs", "eval_and_train_rounds", "imitation_updates"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"Invalid count: {key}")
    reserved = set(prior["protocol"]["evaluation"]["scenario_seeds"])
    for split in ("development", "holdout"):
        reserved.update(factory.experiment["evaluation"][split]["seeds"])
    seeds = settings["scenario_seeds"]
    if (not seeds or len(set(seeds)) != len(seeds) or reserved.intersection(seeds)
            or not all(type(seed) is int and 0 <= seed < 10_000_000 for seed in seeds)):
        raise ValueError("Provide fresh, unique scenario seeds")
    for stage in STAGES:
        for key, value in plan[stage].items():
            if key in ("train", "evaluate") and (not value or len(set(value)) != len(value) or not set(value) <= courses.keys()):
                raise ValueError(f"{stage}.{key} needs unique native tracking courses")
    if len(plan["handoff"]["train"]) * settings["eval_and_train_rounds"] >= 500 or len(plan["alignment"]["train"]) >= 500:
        raise ValueError("Training schedules exceed the reserved seed ranges")
    if set(plan["alignment"]["train"]) & {"endurance_random_25", "endurance_random_peak30",
                                          "speed_straight_20_joint", "moving_reference_curve_joint"}:
        raise ValueError("Save the joint and random endurance courses for evaluation")
    if not 0 < plan["handoff"]["reduced_actor_lr"] < factory.experiment["model"]["actor_lr"]:
        raise ValueError("Reduced Actor learning rate must be positive and below the source value")
    if args.smoke:
        settings.update(scenario_seeds=seeds[:1], episodes_per_seed=2, training_envs=2,
                        eval_and_train_rounds=1, imitation_updates=1)
    return courses, settings


def observations(task, aligned):
    value = task.observe()
    if aligned:
        env = task.native
        position, velocity = observed_state(env)
        shift = velocity * env.delays.clamp_max(env.clock)[:, None] * env.dt
        value[:, :3] -= shift / 2
        # Goal-relative position follows native features, scale and task mode.
        goal_offset = env.observation.shape[-1] + 6
        goal = task.goal_state()[0]
        value[:, goal_offset:goal_offset + 3] = torch.asinh((goal - position - shift) / 30)
    return value


@torch.no_grad()
def evaluate(factory, index, seed, count, model, method, aligned, trim, smoke):
    task = factory.make(index, count, seed, holdout=True)
    original = initial_state_hash(task)
    if trim:
        add_trim(task)
    initial = initial_state_hash(task)
    env = task.native
    controller = baseline_for(task, method, factory.experiment["baselines"]) if method != "student" else None
    horizon = env.steps * env.dt
    windows = ((3, 6), (max(0, horizon - 5), horizon), (max(0, horizon / 2), horizon))
    stats = env.pos.new_zeros((len(windows), 3, count))
    for _ in range(min(8, env.steps) if smoke else env.steps):
        live = env.active.clone()
        action = controller(task) if controller is not None else model.predict_tensor(observations(task, aligned))
        task.step(action)
        time = env.clock * env.dt
        for i, (left, right) in enumerate(windows):
            if left < time <= right:
                error = env.pos[env.clock] - env.vehicle.pos
                along = (error * torch.nn.functional.normalize(env.vel[env.clock], dim=1)).sum(1).abs()
                stats[i, 0] += live
                stats[i, 1] += live & (error.norm(dim=1) > POSITION_TOLERANCE_M)
                stats[i, 2] += along.masked_fill(~live, 0)
        if not bool(env.active.any()):
            break
    measures = stats.cpu().tolist()
    rows = task.cases()
    for slot, row in enumerate(rows):
        row.update(seed=seed, slot=slot)
        for group, values in zip(("3_to_6_s", "last_5_s", "second_half"), measures):
            steps, outside, along = (values[j][slot] for j in range(3))
            row[f"outside_1m_duration_{group}"] = outside * env.dt if steps else None
            row[f"mean_abs_along_error_{group}"] = along / steps if steps else None
    return {"original": original, "initial": initial, "rows": rows}


def evaluate_endpoint(out, names, factory, courses, settings, smoke, progress, stage,
                      checkpoint=None, method="student", aligned=False, trim=False):
    model = make_model(checkpoint, factory.device) if checkpoint is not None else None
    digest = sha256()
    if checkpoint is not None:
        digest.update(canonical_digest(checkpoint["model_config"]).encode())
        for key, value in sorted(checkpoint["model"].items()):
            digest.update(key.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    signature = {"model": digest.hexdigest(), "method": method, "aligned_observation": aligned, "trim": trim}
    results = {}
    for name in names:
        course = factory.courses[courses[name]]
        if method == "aligned_route_pd" and course.level.get("sensor_delay", "none") == "none":
            continue
        results[name] = []
        for seed in settings["scenario_seeds"]:
            path = out / name / f"{seed}.json"
            progress.begin(stage, "eval", f"{name} · {out.name} · 场景种子 {seed}")
            reused = path.exists()
            if reused:
                result = read_json(path)
                if result["endpoint"] != signature:
                    raise ValueError(f"Cached evaluation belongs to a different endpoint: {path}")
            else:
                result = evaluate(factory, course.index, seed, settings["episodes_per_seed"],
                                  model, method, aligned, trim, smoke)
                result["endpoint"] = signature
                write_json(path, result)
            results[name].append(result)
            progress.evaluate_cell(stage, name, out.name, seed, result["rows"], reused)
    print(f"EVAL {out.name}: {len(results)} courses", flush=True)
    return results


def comparison(endpoints, names, factory, courses, contrasts):
    report = {}
    for name in names:
        cells = {key: values[name] for key, values in endpoints.items() if name in values}
        initial = {tuple(row["original"] for row in value) for value in cells.values()}
        by_start = defaultdict(set)
        for method, value in cells.items():
            by_start[method.endswith("_trim")].add(tuple(row["initial"] for row in value))
        if len(initial) != 1 or any(len(values) != 1 for values in by_start.values()):
            raise ValueError(f"Initial scenarios do not match for {name}")
        course = factory.courses[courses[name]]
        horizon = factory.api.duration(course.stage, course.level)
        samples = {key: [row for value in values for row in value["rows"]] for key, values in cells.items()}
        metrics = {}
        for key, rows in samples.items():
            summary = summarize_rows(rows, horizon)
            errors = sorted(row["path_error_p95_m"] for row in rows)
            summary["worst_decile_p95_m"] = mean(errors[-math.ceil(len(errors) / 10):])
            for metric in (k for k in rows[0] if k.startswith(("outside_1m_duration_", "mean_abs_along_error_"))):
                values = [row[metric] for row in rows if row[metric] is not None]
                if values:
                    summary["mean_" + metric] = mean(values)
            metrics[key] = summary
        paired = {}
        for left, right in contrasts:
            if left in samples and right in samples:
                pairs = match_episode_rows(samples[left], samples[right])
                paired[f"{right}_vs_{left}"] = {
                    "gained": sum(not a["success"] and b["success"] for a, b in pairs),
                    "lost": sum(a["success"] and not b["success"] for a, b in pairs),
                }
        report[name] = {"methods": metrics, "paired": paired}
    return report


def handoff(weights, factory, courses, warm, plan, settings, train_seed, smoke, assess, frozen, progress):
    results = {"dagger": assess("dagger", warm)}
    traces = {}
    for arm in ARMS:
        path = weights / f"{arm}.pt"
        if frozen or path.exists():
            saved, _ = load_weights(path)
            if not frozen:
                progress.begin("handoff", "ppo", f"复用 {arm} 的训练权重")
                progress.complete("handoff", "ppo", len(saved["trace"]), reused=True)
        else:
            cfg = dict(warm["model_config"])
            if arm == "reset_adam_low_lr":
                cfg["actor_lr"] = plan["reduced_actor_lr"]
            torch.manual_seed(train_seed)
            model = TracedPPO(OBSERVATION_DIM, OBSERVATION_DIM, cfg, device=factory.device)
            model.load_state_dict(warm["model"])
            model.critic_optimizer.load_state_dict(warm["critic_optimizer"])
            if arm == "keep_adam":
                model.actor_optimizer.load_state_dict(warm["actor_optimizer"])
            model.segments = []
            model.first = None
            trace = []
            for round_index in range(settings["eval_and_train_rounds"]):
                for offset, name in enumerate(plan["train"]):
                    progress.begin("handoff", "ppo", f"{arm} · 第 {round_index + 1} 轮 · {name}")
                    seed = train_seed + round_index * len(plan["train"]) + offset
                    torch.manual_seed(seed)
                    task = factory.make(courses[name], settings["training_envs"], seed)
                    first_segment = len(model.segments)
                    training = ppo_episode(model, task, factory.experiment["training"]["rollout_steps"],
                                           smoke_steps=8 if smoke else None)
                    trace.append(dict(training, course=name, round=round_index + 1,
                                      segments=model.segments[first_segment:]))
                    progress.complete("handoff", "ppo")
                if round_index == 0:
                    first_round = snapshot(model)
                print(f"{arm} round {round_index + 1} complete", flush=True)
            saved = {"first_update": model.first, "round_1": first_round,
                     "final": snapshot(model), "trace": trace}
            save_weights(path, saved)
        traces[arm] = saved["trace"]
        for phase in ("first_update", "round_1"):
            results[f"{arm}_{phase}"] = assess(f"{arm}_{phase}", saved[phase])
        results[f"{arm}_final"] = (results[f"{arm}_round_1"] if settings["eval_and_train_rounds"] == 1
                                   else assess(f"{arm}_final", saved["final"]))
    contrasts = [("dagger", f"{arm}_{phase}") for arm in ARMS
                 for phase in ("first_update", "round_1", "final")]
    contrasts.extend((f"{a}_final", f"{b}_final") for a, b in zip(ARMS, ARMS[1:]))
    return results, contrasts, traces


@torch.no_grad()
def common_labels(factory, courses, names, warm, settings, train_seed, smoke, progress):
    student = make_model(warm, factory.device)
    cfg = factory.experiment["training"]
    bank = {}
    for i, name in enumerate(names):
        progress.begin("alignment", "labels", f"采集配对标签 · {name}")
        torch.manual_seed(train_seed + i)
        index = courses[name]
        task = factory.make(index, settings["training_envs"], train_seed + i)
        env = task.native
        teachers = [teacher_for(task, dict(factory.experiment["teacher"], tracking_method=method, privileged=False))
                    for method in TEACHERS]
        arrays = []
        for _ in range(min(8, env.steps) if smoke else env.steps):
            raw, corrected = observations(task, False), observations(task, True)
            raw_label, corrected_label = (teacher(task) for teacher in teachers)
            if env.clock % cfg["label_stride"] == 0 and bool(env.active.any()):
                arrays.append(tuple(value[env.active].clone() for value in (raw, corrected, raw_label, corrected_label)))
            use_teacher = torch.rand(env.n, 1, device=factory.device) < .5
            task.step(torch.where(use_teacher, raw_label, student.predict_tensor(raw)))
            if not bool(env.active.any()):
                break
        values = [torch.cat(chunks) for chunks in zip(*arrays)]
        count = min(cfg["max_labels_per_rollout"], cfg["replay_capacity_per_course"], len(values[0]))
        selected = torch.randperm(len(values[0]), device=factory.device)[:count]
        bank[index] = [value[selected].cpu() for value in values]
        print(f"Paired alignment labels {name}: {count}", flush=True)
        progress.complete("alignment", "labels")
    return bank


def alignment(weights, factory, courses, warm, plan, settings, train_seed, smoke, assess, frozen, progress):
    path = weights / "paired_labels.pt"
    if frozen or path.exists():
        bank, _ = load_weights(path)
        if not frozen:
            progress.begin("alignment", "labels", "复用配对标签")
            progress.complete("alignment", "labels", len(bank), reused=True)
    else:
        bank = common_labels(factory, courses, plan["train"], warm, settings, train_seed, smoke, progress)
        save_weights(path, bank)
    cfg = factory.experiment["training"]
    results = {"dagger": assess("dagger", warm), "route_pd": assess("route_pd", method="route_pd"),
               "aligned_route_pd": assess("aligned_route_pd", method="aligned_route_pd")}
    fits = {}
    for teacher, method in enumerate(TEACHERS):
        for obs, label in enumerate(("raw_obs", "aligned_obs")):
            arm = f"{method}_{label}"
            path = weights / f"{arm}.pt"
            if frozen or path.exists():
                state, _ = load_weights(path)
                if not frozen:
                    progress.begin("alignment", "fit", f"复用 {arm} 的拟合权重")
                    progress.complete("alignment", "fit", reused=True)
            else:
                progress.begin("alignment", "fit", f"监督拟合 · {arm}")
                torch.manual_seed(train_seed)
                # Use fresh optimizer state to isolate teacher/observation inputs.
                model = AsymmetricPPO(OBSERVATION_DIM, OBSERVATION_DIM, warm["model_config"],
                                      device=factory.device)
                model.load_state_dict(warm["model"])
                replay = DAggerReplay(cfg["replay_capacity_per_course"])
                replay.data = {i: (values[obs], values[teacher + 2]) for i, values in bank.items()}
                fit = fit_imitation(model, replay, min(bank),
                                    dict(cfg, current_replay_fraction=1 / len(bank)),
                                    settings["imitation_updates"])
                state = dict(snapshot(model), fit=fit)
                save_weights(path, state)
                progress.complete("alignment", "fit")
            fits[arm] = state["fit"]
            results[arm] = assess(arm, state, aligned=bool(obs))
    contrasts = [
        ("route_pd_raw_obs", "aligned_route_pd_raw_obs"),
        ("route_pd_aligned_obs", "aligned_route_pd_aligned_obs"),
        ("route_pd_raw_obs", "route_pd_aligned_obs"),
        ("aligned_route_pd_raw_obs", "aligned_route_pd_aligned_obs"),
        ("route_pd", "aligned_route_pd"),
    ]
    return results, contrasts, {"samples_per_course": {str(i): len(v[0]) for i, v in bank.items()}, "fits": fits}


def trim_study(handoff_weights, warm, source, assess):
    models = {"source": source, "dagger": warm, "route_pd": None}
    for arm in ARMS:
        path = handoff_weights / f"{arm}.pt"
        if path.exists():
            saved, _ = load_weights(path)
            models[arm] = saved["final"]
    methods, contrasts = {}, []
    for name, checkpoint in models.items():
        method = "route_pd" if checkpoint is None else "student"
        methods[name] = assess(name, checkpoint, method=method)
        methods[name + "_trim"] = assess(name + "_trim", checkpoint, method=method, trim=True)
        contrasts.append((name, name + "_trim"))
        if name not in ("dagger",):
            contrasts.extend((("dagger", name), ("dagger_trim", name + "_trim")))
    return methods, contrasts, {}



def workload(stages, weights, plan, settings, factory, courses, frozen):
    seeds = len(settings["scenario_seeds"])
    rounds = settings["eval_and_train_rounds"]
    result = {}
    for stage in stages:
        names = plan[stage]["evaluate"]
        if stage == "handoff":
            phases = 2 if rounds == 1 else 3
            steps = {"ppo": 0 if frozen else len(ARMS) * rounds * len(plan[stage]["train"]),
                     "eval": seeds * len(names) * (1 + phases * len(ARMS))}
        elif stage == "alignment":
            delayed = sum(factory.courses[courses[name]].level.get("sensor_delay", "none") != "none"
                          for name in names)
            steps = {"labels": 0 if frozen else len(plan[stage]["train"]),
                     "fit": 0 if frozen else 2 * len(TEACHERS),
                     "eval": seeds * (len(names) * (2 + 2 * len(TEACHERS)) + delayed)}
        else:
            candidates = (len(ARMS) if "handoff" in stages else
                          sum((weights / "handoff" / f"{arm}.pt").exists() for arm in ARMS))
            steps = {"eval": seeds * len(names) * 2 * (3 + candidates)}
        result[stage] = dict(steps, report=1)
    return result


def matches_identity(previous, identity):
    # The predecessor used identical training/evaluation code with no reporting hooks.
    return previous == identity or previous == dict(identity, runner=PRE_REPORTING_RUNNER)


def execute(args):
    torch.set_num_threads(1)
    code = code_identity()
    launch, source, source_digest = read_source(args.source_run, code)
    prior, warm, warm_digest = load_prior(args.prior, args.training_seed, source_digest, code)
    plan = yaml.safe_load(args.experiment.read_text())
    identity = {"code": code, "source": source_digest, "dagger": warm_digest,
                "protocol": canonical_digest(plan), "preset": args.preset,
                "training_seed": args.training_seed, "smoke": args.smoke, "device": args.device,
                "torch": str(torch.__version__), "runner": file_sha256(__file__),
                "helpers": {name: file_sha256(Path(__file__).with_name(name)) for name in
                            ("run_course19_generalization.py", "run_course19_diagnostics.py")}}
    stages = STAGES if args.stage == "all" else (args.stage,)
    if args.frozen_from:
        pilot = read_json(args.frozen_from / "manifest.json")
        if not matches_identity(pilot, dict(identity, preset="pilot")):
            raise ValueError("The frozen pilot must match these inputs, code and smoke mode")
        if plan["presets"]["pilot"]["eval_and_train_rounds"] != plan["presets"]["confirmation"]["eval_and_train_rounds"]:
            raise ValueError("Confirmation must use the same training rounds as the frozen pilot")
        for stage in stages:
            if stage != "trim" and not (args.frozen_from / stage / "comparison.json").is_file():
                raise ValueError(f"The frozen pilot lacks a complete {stage} report")
    weights = args.frozen_from or args.out
    manifest = args.out / "manifest.json"
    if manifest.exists() and not matches_identity(read_json(manifest), identity):
        raise ValueError("The output directory has a different experiment identity")
    with native_api() as api:
        factory = CourseFactory(api, launch["experiment"], launch["curriculum"], args.device)
        courses, settings = validate(args, plan, factory, prior)
        write_json(manifest, identity)
        totals = workload(stages, weights, plan, settings, factory, courses, bool(args.frozen_from))
        progress = Progress(args.out, totals, {stage: plan[stage]["evaluate"] for stage in stages}, settings, identity)
        train_seed = 130_000_000 + args.training_seed * 1000
        try:
            for stage in stages:
                out = args.out / stage
                names = plan[stage]["evaluate"]

                def assess(label, model=None, method="student", aligned=False, trim=False):
                    return evaluate_endpoint(out / "evaluation" / label, names, factory, courses,
                                             settings, args.smoke, progress, stage, model, method, aligned, trim)

                if stage == "handoff":
                    result = handoff(weights / stage, factory, courses, warm, plan[stage], settings, train_seed,
                                     args.smoke, assess, frozen=bool(args.frozen_from), progress=progress)
                elif stage == "alignment":
                    result = alignment(weights / stage, factory, courses, warm, plan[stage], settings, train_seed + 500,
                                        args.smoke, assess, frozen=bool(args.frozen_from), progress=progress)
                else:
                    result = trim_study(weights / "handoff", warm, source, assess)
                endpoints, pairs, training = result
                progress.begin(stage, "report", "生成阶段汇总")
                metrics = comparison(endpoints, names, factory, courses, pairs)
                write_json(out / "comparison.json", {"identity": identity, "training": training, "courses": metrics})
                progress.stage_report(stage, metrics)
                print(f"COMPLETE {stage} {out / 'comparison.json'}", flush=True)
            progress.close("completed")
            print(f"全部所选阶段完成 · {args.out / 'report.html'}", flush=True)
        except KeyboardInterrupt:
            progress.close("interrupted")
            raise
        except Exception as error:
            progress.close("failed", f"{type(error).__name__}: {error}")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, default=PRESET)
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    parser.add_argument("--preset", choices=("pilot", "confirmation"), default="pilot")
    parser.add_argument("--frozen-from", type=Path, help="Evaluate a finished pilot on confirmation scenarios")
    parser.add_argument("--training-seed", type=int, default=71)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        parser.error("Select CPU or CUDA with a visible NVIDIA GPU")
    if not 0 <= args.training_seed < 100_000:
        parser.error("Training seed must be in [0, 100000)")
    if bool(args.frozen_from) != (args.preset == "confirmation"):
        parser.error("Use --frozen-from with --preset confirmation")
    for path in filter(None, (args.source_run, args.prior, args.frozen_from)):
        if path.resolve() in (args.out.resolve(), *args.out.resolve().parents):
            parser.error("Use a new output directory outside both input runs")
    with lock(args.out / ".followup.lock"), capture_log(args.out):
        try:
            execute(args)
        except KeyboardInterrupt:
            print("运行已中断", file=sys.stderr)
            return 130
        except Exception:
            traceback.print_exc()
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
