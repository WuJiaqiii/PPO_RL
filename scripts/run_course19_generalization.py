"""Run controlled Course 19 reference-tracking and formation-following ablations."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import fcntl
import json
import math
from pathlib import Path
import random
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import yaml

from pursuit_rl.artifacts.course19 import LEGACY_REVISION, code_identity
from pursuit_rl.artifacts.io import file_sha256, read_json, write_json
from pursuit_rl.curriculum.native_runtime import native_api
from pursuit_rl.curriculum.task_conditioned import (
    CourseFactory, OBSERVATION_DIM, SCHEMA, configuration_hash,
)
from pursuit_rl.evaluation.pairing import match_episode_rows
from pursuit_rl.learning.ppo import AsymmetricPPO
from pursuit_rl.training.task_conditioned import (
    DAggerReplay, collect_dagger, cpu_state, evaluate_method, fit_imitation,
    ppo_episode, summarize_rows,
)

DEFAULT = ROOT / "configs/task_conditioned/19_generalization_v1.yaml"
# Source maps verified at those commits. These weights can initialize a new
# study across the cleanup and the device-only scoring fix.
PRIOR_SOURCE_MAPS = {
    "cc919990641c582f26a16abb19e65783129d26b66a9182d28688e283c58de2e3": LEGACY_REVISION,
    "9e730422be7b01742c8ee0d571f0b240a9a92221d5421c3a1d3609cb8649de75": "5e352b8a72c3366c41cf58350c8eb3034de3c65e",
}
ARMS = ("ppo_calm", "ppo_diverse", "ppo_rehearsal")
SCENARIO_OFFSET = 70_000_000


def canonical_digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode()).hexdigest()


def read_source(path, current_code):
    launch = read_json(path / "launch.json")
    identity = launch["identity"]
    fingerprint = configuration_hash(launch["experiment"], launch["curriculum"])
    if identity["smoke"] or identity["configuration_sha256"] != fingerprint:
        raise ValueError("Expected an intact, full Course 19 source run")
    source_code = identity["code"]
    if source_code != current_code and canonical_digest(source_code) not in PRIOR_SOURCE_MAPS:
        revisions = ", ".join(PRIOR_SOURCE_MAPS.values())
        raise ValueError(f"Use a current Course 19 run or one with the source map of {revisions}")
    payload = (path / "last_accepted.pt").read_bytes()
    saved = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    if (saved.get("schema") != SCHEMA or saved["identity"] != identity
            or saved["observation_dim"] != OBSERVATION_DIM or saved["runtime_pd"]):
        raise ValueError("Source checkpoint and launch do not match the Course 19 student schema")
    if not saved["progress"]["passed"]:
        raise ValueError("Source must include at least one passed course")
    # This is a new experiment from frozen weights, with new optimizers and labels.
    source = {"model": saved["model"], "model_config": saved["model_config"],
              "passed_courses": saved["progress"]["passed"]}
    return launch, source, sha256(payload).hexdigest()


def index_protocol(factory, plan):
    courses = {course.name: course for course in factory.courses if course.family in ("follow", "track")}
    training, evaluation = plan["training"], plan["evaluation"]
    for value in (training["rounds"], training["environments_per_course"], training["dagger_updates"],
                  training["rehearsal_updates_per_round"], evaluation["episodes_per_seed"]):
        if type(value) is not int or value < 1:
            raise ValueError("Experiment counts must be positive integers")
    if not math.isfinite(training["rehearsal_lr"]) or training["rehearsal_lr"] <= 0:
        raise ValueError("Rehearsal learning rate must be positive and finite")
    shared = tuple(training["shared_courses"])
    pairs = training["disturbance_pairs"]
    if not shared or len(set(shared)) != len(shared) or not pairs:
        raise ValueError("Specify unique shared courses and at least one disturbance pair")
    calm = shared + tuple(before for before, _ in pairs)
    diverse = shared + tuple(after for _, after in pairs)
    warm_courses = tuple(dict.fromkeys(calm))
    rehearsal = training["rehearsal_courses"]
    groups = evaluation["groups"]
    grouped = [name for group in groups.values() for name in group]
    withheld = evaluation["withheld_groups"]
    if (not rehearsal or len(set(rehearsal)) != len(rehearsal) or not set(rehearsal) <= set(warm_courses)
            or not groups or not all(groups.values()) or len(set(grouped)) != len(grouped)
            or not withheld or not set(withheld) <= groups.keys()
            or (set(calm) | set(diverse)) & {name for key in withheld for name in groups[key]}):
        raise ValueError("Check rehearsal courses, unique evaluation courses and withheld groups")
    unknown = (set(calm) | set(diverse) | set(grouped)) - courses.keys()
    if unknown:
        raise ValueError(f"Unknown following or tracking courses: {sorted(unknown)}")
    for before, after in pairs:
        a, b = courses[before], courses[after]
        changed = {key for key in a.level.keys() | b.level.keys() if a.level.get(key) != b.level.get(key)}
        if a.stage != b.stage or not changed <= {"id", "wind", "sensor_delay"} or not changed & {"wind", "sensor_delay"}:
            raise ValueError(f"Disturbance pair must vary only wind or delay: {before}, {after}")
    reserved = {seed for split in ("development", "holdout")
                for seed in factory.experiment["evaluation"][split]["seeds"]}
    seeds = evaluation["scenario_seeds"]
    if (not seeds or len(set(seeds)) != len(seeds) or set(seeds) & reserved
            or not all(type(seed) is int and 0 <= seed < 10_000_000 for seed in seeds)):
        raise ValueError("Evaluation needs unique fresh scenario seeds below 10,000,000")
    if len(calm) * training["rounds"] > 2900 or len(warm_courses) > 100:
        raise ValueError("Too many training slots for the reserved scenario seed ranges")
    return courses, warm_courses, dict(zip(ARMS, (calm, diverse, diverse)))


def make_model(checkpoint, device, train=False):
    model = AsymmetricPPO(OBSERVATION_DIM, OBSERVATION_DIM, checkpoint["model_config"],
                          device=device, create_optimizers=train)
    model.load_state_dict(checkpoint["model"])
    if train and "actor_optimizer" in checkpoint:
        model.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        model.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
    return model.train(train)


def save_state(path, model, **metadata):
    checkpoint = dict(metadata, model_config=model.config, model=cpu_state(model.state_dict()),
                      actor_optimizer=cpu_state(model.actor_optimizer.state_dict()),
                      critic_optimizer=cpu_state(model.critic_optimizer.state_dict()))
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def fit_balanced(model, replay, training, updates, lr):
    settings = dict(training, current_replay_fraction=1 / len(replay.data), imitation_lr=lr)
    return fit_imitation(model, replay, min(replay.data), settings, updates)


def prepare_dagger(path, source, factory, courses, training, seed_base, names, smoke_steps):
    if path.exists():
        return torch.load(path, weights_only=True, map_location="cpu")
    torch.manual_seed(seed_base)
    model = make_model(source, factory.device, train=True)
    cfg = factory.experiment["training"]
    replay = DAggerReplay(cfg["replay_capacity_per_course"])
    labels = {}
    for offset, name in enumerate(names):
        index = courses[name].index
        task = factory.make(index, training["environments_per_course"], seed_base + offset)
        observations, targets, log = collect_dagger(
            model, task, factory.experiment["teacher"], .5, cfg["label_stride"],
            cfg["max_labels_per_rollout"], smoke_steps=smoke_steps,
        )
        replay.add(index, observations, targets)
        labels[name] = log
    fit = fit_balanced(model, replay, cfg, training["dagger_updates"], cfg["imitation_lr"])
    save_state(path, model, replay=replay.data, labels=labels, fit=fit)
    print(f"{path.parent.name} DAgger complete: { {name: log['samples'] for name, log in labels.items()} }", flush=True)
    return torch.load(path, weights_only=True, map_location="cpu")


class BudgetedPolicy(AsymmetricPPO):
    """Record the optimizer work that PPO actually performed for each course."""
    def update(self, buffer):
        metrics = super().update(buffer)
        self.actor_steps += metrics["actor_minibatches"]
        self.critic_steps += metrics["critic_minibatches"]
        self.kl_stops += int(metrics["early_stop"])
        return metrics


def train_arm(path, arm, schedule, warm, factory, courses, training, base_seed, smoke_steps):
    state = torch.load(path, weights_only=True, map_location="cpu") if path.exists() else warm
    rounds = state.get("round_log", [])
    if len(rounds) == training["rounds"]:
        return state
    model = BudgetedPolicy(OBSERVATION_DIM, OBSERVATION_DIM, state["model_config"], device=factory.device)
    model.load_state_dict(state["model"])
    model.actor_optimizer.load_state_dict(state["actor_optimizer"])
    model.critic_optimizer.load_state_dict(state["critic_optimizer"])
    config = factory.experiment["training"]
    rehearsal = DAggerReplay(config["replay_capacity_per_course"])
    if arm == "ppo_rehearsal":
        rehearsal.data = {courses[name].index: warm["replay"][courses[name].index]
                          for name in training["rehearsal_courses"]}
    for round_index in range(len(rounds), training["rounds"]):
        # Permute slots, so the treatment/control arms have the same order and
        # paired random seeds even when the chosen course differs.
        slots = list(range(len(schedule)))
        random.Random(base_seed + round_index).shuffle(slots)
        logs = []
        for slot in slots:
            name = schedule[slot]
            seed = base_seed + 100 + round_index * len(schedule) + slot
            torch.manual_seed(seed)
            task = factory.make(courses[name].index, training["environments_per_course"], seed)
            model.actor_steps = model.critic_steps = model.kl_stops = 0
            stats = ppo_episode(model, task, config["rollout_steps"], smoke_steps=smoke_steps)
            logs.append(dict(stats, course=name, scenario_seed=seed,
                             actor_minibatches=model.actor_steps, critic_minibatches=model.critic_steps,
                             kl_stops=model.kl_stops))
        imitation = None
        if rehearsal.data:
            torch.manual_seed(base_seed + 3000 + round_index)
            imitation = fit_balanced(model, rehearsal, config,
                                     training["rehearsal_updates_per_round"], training["rehearsal_lr"])
        rounds.append({"round": round_index + 1, "rollouts": logs, "rehearsal": imitation})
        save_state(path, model, round_log=rounds)
        print(f"{path.parent.name} {arm} round {round_index + 1}: "
              f"{sum(log['transitions'] for log in logs)} transitions", flush=True)
    return torch.load(path, weights_only=True, map_location="cpu")


def method_evaluation(out, label, method, factory, courses, settings, model, digest, smoke_steps):
    results = {}
    for names in settings["groups"].values():
        for name in names:
            course = courses[name]
            if method == "aligned_route_pd" and course.level.get("sensor_delay", "none") == "none":
                continue
            cells = []
            for seed in settings["scenario_seeds"]:
                path = out / label / name / f"{seed}.json"
                if path.exists():
                    cell = read_json(path)
                    if cell["model_sha256"] != digest or cell["method"] != method:
                        raise ValueError(f"Cached evaluation does not match endpoint: {path}")
                else:
                    record = evaluate_method(factory, model, course.index, seed,
                                             settings["episodes_per_seed"], method,
                                             smoke_steps=smoke_steps)
                    cell = dict(record, model_sha256=digest, method=method)
                    write_json(path, cell)
                cells.append(cell)
            results[name] = cells
    print(f"EVAL {label}: {len(results)} courses available", flush=True)
    return results


def compare(courses, settings, endpoints, factory):
    comparisons, groups = {}, {}
    for group, names in settings["groups"].items():
        for name in names:
            runs = {label: value[name] for label, value in endpoints.items() if name in value}
            initial_hashes = {tuple(cell["initial_state_sha256"] for cell in cells) for cells in runs.values()}
            if len(initial_hashes) != 1:
                raise ValueError(f"Unpaired initial scenarios: {name}")
            samples = {label: [row for cell in cells for row in cell["episodes"]] for label, cells in runs.items()}
            course = courses[name]
            horizon = factory.api.duration(course.stage, course.level)
            metrics = {label: summarize_rows(rows, horizon) for label, rows in samples.items()}
            for label, rows in samples.items():
                errors = sorted(row["path_error_p95_m"] for row in rows)
                metrics[label]["worst_decile_mean_episode_p95_m"] = mean(errors[-math.ceil(len(errors) / 10):])
            contrasts = [("source", "dagger"), ("dagger", "ppo_calm"),
                         ("ppo_calm", "ppo_diverse"), ("ppo_diverse", "ppo_rehearsal")]
            for baseline in ("route_pd", "aligned_route_pd"):
                if baseline in samples:
                    contrasts.extend((baseline, student) for student in ("source", "dagger", *ARMS))
            deltas = {}
            for left, right in contrasts:
                pairs = match_episode_rows(samples[left], samples[right])
                deltas[f"{right}_vs_{left}"] = {
                    "gained": sum(not a["success"] and b["success"] for a, b in pairs),
                    "lost": sum(a["success"] and not b["success"] for a, b in pairs),
                }
            comparisons[name] = {"metrics": metrics, "paired": deltas}
        groups[group] = {}
        for label in endpoints:
            metrics = [comparisons[name]["metrics"][label] for name in names if label in comparisons[name]["metrics"]]
            if metrics:
                groups[group][label] = {
                    "courses_scored": len(metrics),
                    "mean_course_success_rate": mean(row["success_rate"] for row in metrics),
                    "mean_course_tail_p95_m": mean(row["worst_decile_mean_episode_p95_m"] for row in metrics),
                    **{key: sum(row[key] for row in metrics) for key in
                       ("boundary_exits", "spacing_safety_stops", "envelope_stops")},
                }
    return {"courses": comparisons, "groups": groups}


def arm_budget(round_log):
    logs = [log for row in round_log for log in row["rollouts"]]
    return {"course_visits": dict(Counter(log["course"] for log in logs)),
            **{key: sum(log[key] for log in logs) for key in
               ("transitions", "updates", "actor_minibatches", "critic_minibatches", "kl_stops")},
            "rehearsal_updates": sum(row["rehearsal"]["updates"] for row in round_log if row["rehearsal"])}


def run_study(args, factory, source, identity, plan):
    courses, warm_courses, schedules = index_protocol(factory, plan)
    training = plan["training"].copy()
    passed = set(source["passed_courses"])
    missing = [name for name in training["rehearsal_courses"] if courses[name].index not in passed]
    if missing:
        raise ValueError(f"Source must have passed the rehearsal courses: {', '.join(missing)}")
    settings = plan["evaluation"].copy()
    smoke_steps = 8 if args.smoke else None
    if args.smoke:
        training.update(rounds=1, environments_per_course=2, dagger_updates=1, rehearsal_updates_per_round=1)
        settings.update(scenario_seeds=settings["scenario_seeds"][:1], episodes_per_seed=2)
    manifest = args.out / "manifest.json"
    if manifest.exists() and read_json(manifest) != identity:
        raise ValueError("The output directory belongs to a different study")
    write_json(manifest, identity)
    raw = args.out / "evaluation"

    def assess(directory, label, method, model=None, digest=None):
        return method_evaluation(directory, label, method, factory, courses,
                                 settings, model, digest, smoke_steps)

    frozen = {"source": assess(raw, "source", "student", make_model(source, factory.device),
                               identity["source_checkpoint_sha256"]),
              "route_pd": assess(raw, "route_pd", "route_pd"),
              "aligned_route_pd": assess(raw, "aligned_route_pd", "aligned_route_pd")}
    for seed in args.training_seeds:
        out = args.out / f"seed_{seed}"
        out.mkdir(exist_ok=True)
        base_seed = SCENARIO_OFFSET + seed * 10_000
        dagger_path = out / "dagger.pt"
        warm = prepare_dagger(dagger_path, source, factory, courses, training, base_seed,
                              warm_courses, smoke_steps)
        endpoints = dict(frozen)
        endpoints["dagger"] = assess(out / "evaluation", "dagger", "student",
                                     make_model(warm, factory.device), file_sha256(dagger_path))
        budgets = {}
        for arm, schedule in schedules.items():
            path = out / f"{arm}.pt"
            state = train_arm(path, arm, schedule, warm, factory, courses, training, base_seed, smoke_steps)
            budgets[arm] = arm_budget(state["round_log"])
            write_json(out / f"{arm}_rounds.json", state["round_log"])
            endpoints[arm] = assess(out / "evaluation", arm, "student",
                                    make_model(state, factory.device), file_sha256(path))
        report = compare(courses, settings, endpoints, factory)
        write_json(out / "comparison.json", dict(report, training_seed=seed, budgets=budgets, smoke=args.smoke))
    by_seed = {str(seed): read_json(args.out / f"seed_{seed}/comparison.json")["groups"]
               for seed in args.training_seeds}
    write_json(args.out / "comparison.json", {"identity": identity, "groups_by_training_seed": by_seed})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, default=DEFAULT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--training-seeds", nargs="+", type=int, default=[71, 171, 271])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.run_dir, args.out = args.run_dir.resolve(), args.out.resolve()
    if args.run_dir == args.out or args.run_dir in args.out.parents:
        parser.error("Use an output directory outside the source run")
    seeds = args.training_seeds
    if len(set(seeds)) != len(seeds) or not all(0 <= seed < 100_000 for seed in seeds):
        parser.error("Use distinct training seeds between 0 and 99,999")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        parser.error("Select CPU or CUDA with an available NVIDIA GPU")
    torch.set_num_threads(1)
    plan = yaml.safe_load(args.experiment.read_text(encoding="utf-8"))
    code = code_identity()
    launch, source, source_hash = read_source(args.run_dir, code)
    identity = {"smoke": args.smoke, "device": args.device, "torch_version": str(torch.__version__),
                "training_seeds": seeds, "protocol_sha256": canonical_digest(plan), "protocol": plan,
                "runner_sha256": file_sha256(__file__), "source_checkpoint_sha256": source_hash,
                "source_identity": launch["identity"], "code": code}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".generalization.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Study already running: {args.out}") from error
        with native_api() as api:
            factory = CourseFactory(api, launch["experiment"], launch["curriculum"], args.device)
            run_study(args, factory, source, identity, plan)


if __name__ == "__main__":
    main()
