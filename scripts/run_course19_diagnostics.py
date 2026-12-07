"""Paired screening, initialization checks and same-checkpoint training ablations."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import math
import random
from statistics import mean, median
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from pursuit_rl.artifacts.course19 import ORIGINAL_CODE_HINT, code_identity
from pursuit_rl.artifacts.io import file_sha256, read_json, write_json
from pursuit_rl.curriculum.controllers import baseline_for
from pursuit_rl.curriculum.native_runtime import native_api
from pursuit_rl.curriculum.task_conditioned import (
    CourseFactory, OBSERVATION_DIM, SCHEMA, configuration_hash,
)
from pursuit_rl.evaluation.pairing import match_episode_rows
from pursuit_rl.learning.ppo import AsymmetricPPO
from pursuit_rl.training.task_conditioned import (
    DAggerReplay, collect_dagger, cpu_state, fit_imitation, initial_state_hash,
    ppo_episode, summarize_rows,
)

CURRENT = "speed_straight_30"
ANCHORS = tuple(f"speed_straight_{speed}" for speed in ("125", "15", "20", "275"))
TRIM = (ANCHORS[0], ANCHORS[1], ANCHORS[2], "speed_straight_25", ANCHORS[3], CURRENT)
AUXILIARY = "unseen_gust"
BRANCH_SCHEMA = "course19-diagnostic-branch-v1"
DEFAULT_SEEDS = {"panel": (531101, 531102, 531103, 531104), "trim": (531211, 531212, 531213, 531214), "fork": (531301, 531302)}


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another process is writing {path.parent}") from error
        yield


def model_blob(path):
    raw = path.read_bytes()
    return torch.load(BytesIO(raw), map_location="cpu", weights_only=True), sha256(raw).hexdigest()


def checkpoint_from_run(path, identity):
    value, digest = model_blob(path)
    if value.get("schema") != SCHEMA or value.get("identity") != identity:
        raise ValueError(f"Checkpoint and launch identity disagree: {path}")
    return value, digest


def model_from(checkpoint, device, train=False):
    model = AsymmetricPPO(OBSERVATION_DIM, OBSERVATION_DIM, checkpoint["model_config"],
                          device=device, create_optimizers=train)
    model.load_state_dict(checkpoint["model"])
    if train:
        model.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        model.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
    return model.train(train)


def save_branch(path, model, source_digest, fingerprint, smoke):
    payload = {"schema": BRANCH_SCHEMA, "source_sha256": source_digest,
               "configuration_sha256": fingerprint, "smoke": smoke, "model_config": model.config,
               "model": cpu_state(model.state_dict()),
               "actor_optimizer": cpu_state(model.actor_optimizer.state_dict()),
               "critic_optimizer": cpu_state(model.critic_optimizer.state_dict())}
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def seeds_for(args, experiment):
    seeds = args.seeds or DEFAULT_SEEDS[args.action]
    reserved = {s for split in ("development", "holdout") for s in experiment["evaluation"][split]["seeds"]}
    if not args.smoke and (len(seeds) != len(set(seeds)) or not all(0 <= s < 10_000_000 for s in seeds) or reserved.intersection(seeds)):
        raise ValueError("Use distinct, new evaluation seeds below 10,000,000")
    return tuple(seeds[:1] if args.smoke else seeds)


def add_trim(task):
    """Change only the initial attitude, thrust and angular rate."""
    env = task.native
    vehicle, physics = env.vehicle, env.plant.cfg["physics"]
    relative_air = vehicle.vel - env.wind[0]
    force = vehicle.drag[:, None] * relative_air * relative_air.norm(dim=1, keepdim=True)
    force[:, 2] -= physics["gravity"]
    axis = -torch.nn.functional.normalize(force, dim=1)
    yaw = torch.atan2(vehicle.rot[:, 1, 0], vehicle.rot[:, 0, 0])
    heading = torch.stack((yaw.cos(), yaw.sin(), torch.zeros_like(yaw)), dim=1)
    left = torch.nn.functional.normalize(torch.linalg.cross(axis, heading, dim=1), dim=1)
    front = torch.linalg.cross(left, axis, dim=1)
    thrust = vehicle.mass_ratio * force.norm(dim=1)
    tilt = torch.rad2deg(torch.acos(axis[:, 2].clamp(-1, 1)))
    valid = ((thrust >= physics["thrust_min"]) & (thrust <= physics["thrust_max"])
             & (tilt <= env.profile["tilt_limit_deg"]))
    if not bool(valid.all()):
        raise ValueError("An initial equilibrium exceeds the existing tilt or thrust limits")
    vehicle.rot = torch.stack((front, left, axis), dim=2)
    vehicle.thrust = thrust
    vehicle.rate.zero_()


@torch.no_grad()
def evaluate_case(factory, index, seed, count, model, baseline=None, trim=False, smoke=False):
    task = factory.make(index, count, seed, holdout=True)
    original_hash = initial_state_hash(task)
    if trim:
        add_trim(task)
    initial_hash = initial_state_hash(task)
    env = task.native
    controller = baseline_for(task, baseline, factory.experiment["baselines"]) if baseline else None
    start_heading = torch.nn.functional.normalize(env.vel[0, :, :2], dim=1)
    phase_times = ((3., 6.), (max(0, env.steps * env.dt - 5), env.steps * env.dt))
    # Rows count only live steps. The default scoring still comes from TaskBatch.
    stats = torch.zeros((len(phase_times), 3, count), device=env.vehicle.pos.device)
    stop = min(env.steps, 8) if smoke else env.steps
    straight = task.course.name.startswith("speed_straight_") and env.steps * env.dt == 20
    for _ in range(stop):
        live = env.active.clone()
        action = controller(task) if controller else model.predict_tensor(task.observe())
        task.step(action)
        t = env.clock * env.dt
        for phase, (start, end) in enumerate(phase_times):
            if start < t <= end:
                error = env.pos[env.clock] - env.vehicle.pos
                stats[phase, 0] += live
                stats[phase, 1] += live & (error.norm(dim=1) > 1.)
                if straight:
                    along = (error[:, :2] * start_heading).sum(1).abs()
                    stats[phase, 2] += torch.where(live, along, 0.)
        if not bool(env.active.any()):
            break
    rows = task.cases()
    measures = stats.cpu().tolist()
    for slot, row in enumerate(rows):
        row.update(seed=seed, slot=slot)
        for phase, name in enumerate(("3_to_6_s", "last_5_s")):
            observed, outside, along = (column[slot] for column in measures[phase])
            row[f"outside_1m_duration_{name}"] = outside * env.dt if observed else None
            row[f"mean_abs_along_error_m_{name}"] = along / observed if straight and observed else None
    return {"original_state_sha256": original_hash, "initial_state_sha256": initial_hash,
            "horizon_s": env.steps * env.dt, "episodes": rows}


def combine(cells):
    rows = [row for cell in cells for row in cell["episodes"]]
    report = summarize_rows(rows, cells[0]["horizon_s"])
    p95 = sorted(row["path_error_p95_m"] for row in rows)
    report["worst_decile_mean_episode_p95_m"] = mean(p95[-math.ceil(len(rows) / 10):])
    for key in ("outside_1m_duration_3_to_6_s", "outside_1m_duration_last_5_s", "mean_abs_along_error_m_last_5_s"):
        values = [row[key] for row in rows if row[key] is not None]
        if values:
            report[f"median_{key}"] = median(values)
    return report, rows


def paired_changes(reference, candidate):
    pairs = match_episode_rows(reference, candidate)
    return {"gained": sum(not before["success"] and after["success"] for before, after in pairs),
            "lost": sum(before["success"] and not after["success"] for before, after in pairs)}


def selected_courses(factory, args):
    supported = {course.name: course.index for course in factory.courses
                 if course.index < 40 and course.family in ("follow", "track")}
    if args.action == "trim":
        allowed = TRIM
    else:
        allowed = tuple(supported)
    names = tuple(args.courses or allowed)
    if args.smoke and not args.courses:
        names = (CURRENT,)
    if not set(names) <= set(allowed) or len(set(names)) != len(names):
        raise ValueError("Choose unique courses from the selected screening mode")
    return {name: supported[name] for name in names}


def validate_cell(saved, identity, course, seed):
    if saved["identity"] != identity or saved["course"] != course or saved["seed"] != seed:
        raise ValueError("A cached result belongs to a different experiment")
    for configuration in saved["conditions"].values():
        if len({cell["initial_state_sha256"] for cell in configuration.values()}) != 1:
            raise ValueError("Controllers did not share the initial state")
    if len({cell["original_state_sha256"] for c in saved["conditions"].values() for cell in c.values()}) != 1:
        raise ValueError("A variant changed the underlying scenario")


def summarize_sweep(paths, by_name, seeds, identity, complete):
    results = {}
    for name in by_name:
        all_cells = {}
        for seed in seeds:
            path = paths[name, seed]
            if not path.exists():
                continue
            saved = read_json(path)
            validate_cell(saved, identity, name, seed)
            for condition, methods in saved["conditions"].items():
                for method, cell in methods.items():
                    all_cells.setdefault(condition, {}).setdefault(method, []).append(cell)
        if not all_cells:
            continue
        conditions = {condition: {method: combine(cells) for method, cells in methods.items()}
                      for condition, methods in all_cells.items()}
        record = {condition: {method: report for method, (report, rows) in methods.items()}
                  for condition, methods in conditions.items()}
        record["paired_vs_pd"] = {condition: {method: paired_changes(methods["route_pd"][1], rows)
                                  for method, (_, rows) in methods.items() if method != "route_pd"}
                                  for condition, methods in conditions.items()}
        record["paired_last_vs_last_accepted"] = {
            condition: paired_changes(methods["last_accepted"][1], methods["last"][1])
            for condition, methods in conditions.items()
        }
        if "trim" in conditions:
            record["paired_trim_vs_native"] = {method: paired_changes(conditions["native"][method][1], rows)
                                               for method, (_, rows) in conditions["trim"].items()}
        results[name] = record
    return {"identity": identity, "complete": complete, "courses": results}


def sweep(args, factory, identity, checkpoints, seeds):
    by_name = selected_courses(factory, args)
    count = 2 if args.smoke else args.episodes
    models = {name: model_from(checkpoint, args.device) for name, checkpoint in checkpoints.items()}
    conditions = ("native", "trim") if args.action == "trim" else ("native",)
    identity = dict(identity, courses=list(by_name), episodes_per_seed=count, conditions=list(conditions))
    shard, total = args.shard
    jobs = [(name, seed) for name in by_name for seed in seeds]
    paths = {(name, seed): args.out / "rounds" / name / f"{seed}.json" for name, seed in jobs}
    for name, seed in jobs[shard - 1::total]:
        path = paths[name, seed]
        with lock(path.with_suffix(".lock")):
            if path.exists():
                validate_cell(read_json(path), identity, name, seed)
                continue
            index = by_name[name]
            baselines = ["route_pd"]
            if factory.courses[index].level.get("sensor_delay", "none") != "none":
                baselines.append("aligned_route_pd")
            payload = {"identity": identity, "course": name, "seed": seed, "conditions": {}}
            for condition in conditions:
                cells = {method: evaluate_case(factory, index, seed, count, model,
                                              trim=condition == "trim", smoke=args.smoke)
                         for method, model in models.items()}
                cells.update({method: evaluate_case(factory, index, seed, count, None, baseline=method,
                                                    trim=condition == "trim", smoke=args.smoke) for method in baselines})
                payload["conditions"][condition] = cells
            validate_cell(payload, identity, name, seed)
            write_json(path, payload)
            print(f"{name} seed={seed}: { {c: {m: sum(r['success'] for r in v['episodes']) for m, v in ms.items()} for c, ms in payload['conditions'].items()} }", flush=True)
    # The final single-shard call can reuse every completed cell.
    if total == 1:
        complete = all(path.exists() for path in paths.values())
        write_json(args.out / "comparison.json", summarize_sweep(paths, by_name, seeds, identity, complete))


def assess(factory, model, locations, seeds, count, smoke):
    results = {}
    for name, index in locations.items():
        cells = [evaluate_case(factory, index, seed, count, model, smoke=smoke) for seed in seeds]
        results[name] = {"summary": combine(cells)[0], "cells": cells}
    return results


def observed_ppo(model, task, cfg, smoke):
    values = []
    original = model.update
    def update(buffer):
        metrics = original(buffer)
        values.append({key: metrics[key] for key in ("approx_kl", "clip_fraction", "actor_minibatches",
                                                     "critic_minibatches", "early_stop")})
        return metrics
    model.update = update
    try:
        outcome = ppo_episode(model, task, cfg["rollout_steps"], smoke_steps=8 if smoke else None)
    finally:
        model.update = original
    return dict(outcome, minibatch_diagnostics=values)


def fork(args, factory, identity, accepted, seeds):
    names = (*ANCHORS, CURRENT, AUXILIARY)
    by_name = {course.name: course.index for course in factory.courses if course.name in names}
    current = by_name[CURRENT]
    old_pool = [course.name for course in factory.courses if course.index < current
                and course.name.startswith("speed_straight_")]
    if len(old_pool) != 10 or len(by_name) != len(names) or accepted["progress"]["next_level"] != current:
        raise ValueError("Fork requires the saved pre-30 m/s Course 19 checkpoint")
    config = factory.experiment["training"]
    phases = {name: by_name[name] for name in names if name != AUXILIARY}
    training_seed = args.seed
    count = 2 if args.smoke else args.episodes
    current_envs = 2 if args.smoke else args.current_envs
    old_envs = 2 if args.smoke else args.old_envs
    warmup_updates = 1 if args.smoke else args.imitation_updates
    rounds = 1 if args.smoke else args.rounds
    local_rng = random.Random(training_seed)
    schedules = {
        "ppo_random": [local_rng.choice(old_pool) for _ in range(rounds)],
        "ppo_quota": [ANCHORS[i % len(ANCHORS)] for i in range(rounds)],
    }
    indexed = {c.name: c.index for c in factory.courses}
    identity = dict(identity, fork_seed=training_seed, episodes_per_seed=count,
                    current_envs=current_envs, old_envs=old_envs, rounds=rounds,
                    imitation_updates=warmup_updates, schedules=schedules)
    fingerprint, source = identity["configuration_sha256"], identity["checkpoints"]["last_accepted"]
    manifest = args.out / "manifest.json"
    with lock(args.out / ".fork.lock"):
        if manifest.exists() and read_json(manifest) != identity:
            raise ValueError("Use a fresh output folder for a different experiment")
        write_json(manifest, identity)
        shared_file = args.out / "dagger_only.pt"
        warm_log = args.out / "dagger_only.json"
        # Preparation can be rerun after an interruption. A completed fork has
        # both its saved weights and metrics before PPO runs are launched.
        if not (shared_file.exists() and warm_log.exists()):
            torch.manual_seed(training_seed)
            model = model_from(accepted, args.device, train=True)
            pre = assess(factory, model, by_name, seeds, count, args.smoke)
            replay = DAggerReplay(config["replay_capacity_per_course"])
            replay.data = dict(accepted["replay"])
            counts = {}
            for offset, name in enumerate((CURRENT, *ANCHORS, AUXILIARY)):
                index = by_name[name]
                task = factory.make(index, current_envs if index == current else old_envs,
                                    50_000_000 + training_seed * 1000 + offset)
                observations, targets, log = collect_dagger(model, task, factory.experiment["teacher"], .5,
                    config["label_stride"], config["max_labels_per_rollout"], smoke_steps=8 if args.smoke else None)
                replay.add(index, observations, targets)
                counts[name] = log
            loss = fit_imitation(model, replay, current, config, warmup_updates)
            after = assess(factory, model, by_name, seeds, count, args.smoke)
            save_branch(shared_file, model, source, fingerprint, args.smoke)
            write_json(warm_log, {"before": pre, "after": after, "labels": counts, "fit": loss})
            print("Shared DAgger checkpoint written", flush=True)
        shared, shared_hash = model_blob(shared_file)
        if shared["source_sha256"] != source or shared["configuration_sha256"] != fingerprint:
            raise ValueError("The shared DAgger checkpoint provenance is inconsistent")
        for arm, schedule in schedules.items():
            arm_file = args.out / f"{arm}.pt"
            arm_log = args.out / f"{arm}.json"
            if arm_file.exists() and arm_log.exists():
                log = read_json(arm_log)
                if log["shared_sha256"] != shared_hash:
                    raise ValueError("The cached training arm uses a different DAgger checkpoint")
                continue
            model = model_from(shared, args.device, train=True)
            rounds_log = []
            for round_index, old_course in enumerate(schedule, 1):
                started = time.monotonic()
                # Match scenario RNG and policy sampling RNG by round/phase.
                # The sampled reference and resulting trajectories depend on the arm.
                seed_base = 60_000_000 + training_seed * 1000 + 2 * round_index
                torch.manual_seed(seed_base)
                current_log = observed_ppo(model, factory.make(current, current_envs, seed_base), config, args.smoke)
                after_current = assess(factory, model, phases, seeds, count, args.smoke)
                torch.manual_seed(seed_base + 1)
                old_log = observed_ppo(model, factory.make(indexed[old_course], old_envs, seed_base + 1), config, args.smoke)
                after_old = assess(factory, model, by_name if round_index == rounds else phases, seeds, count, args.smoke)
                rounds_log.append({"round": round_index, "old_course": old_course, "current_ppo": current_log,
                                   "old_ppo": old_log, "after_current": after_current, "after_old": after_old,
                                   "elapsed_seconds": time.monotonic() - started})
                write_json(args.out / f"{arm}.partial.json", {"rounds": rounds_log, "shared_sha256": shared_hash})
                print(f"{arm} round={round_index} old={old_course} after={ {name: cell['summary']['successes'] for name, cell in after_old.items()} }", flush=True)
            save_branch(arm_file, model, source, fingerprint, args.smoke)
            write_json(arm_log, {"rounds": rounds_log, "shared_sha256": shared_hash})
        before, dagger = (read_json(warm_log)[phase] for phase in ("before", "after"))
        endpoints = {"source": before, "dagger_only": dagger}
        budgets = {}
        for arm in schedules:
            arm_rows = read_json(args.out / f"{arm}.json")["rounds"]
            endpoints[arm] = arm_rows[-1]["after_old"]
            logs = [row[key] for row in arm_rows for key in ("current_ppo", "old_ppo")]
            budgets[arm] = {"old_course_visits": dict(Counter(schedules[arm])),
                            "actual_transitions": sum(row["transitions"] for row in logs),
                            "actual_segment_updates": sum(row["updates"] for row in logs),
                            "actual_actor_minibatches": sum(b["actor_minibatches"] for row in logs for b in row["minibatch_diagnostics"])}
        by_course = {}
        for name in by_name:
            start_hashes = {tuple(cell["initial_state_sha256"] for cell in values[name]["cells"])
                            for values in endpoints.values()}
            if len(start_hashes) != 1:
                raise ValueError("Training branch endpoints did not use paired evaluation scenarios")
            rows = {phase: [row for cell in values[name]["cells"] for row in cell["episodes"]]
                    for phase, values in endpoints.items()}
            by_course[name] = {"metrics": {phase: values[name]["summary"] for phase, values in endpoints.items()},
                               "paired_vs_source": {phase: paired_changes(rows["source"], sample)
                                                    for phase, sample in rows.items() if phase != "source"},
                               "paired_quota_vs_random": paired_changes(rows["ppo_random"], rows["ppo_quota"])}
        write_json(args.out / "comparison.json", {"identity": identity, "budgets": budgets, "courses": by_course})


def parse_shard(value):
    try:
        index, total = map(int, value.split("/"))
        if 1 <= index <= total:
            return index, total
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected shard k/n with 1 <= k <= n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("panel", "trim", "fork"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--courses", nargs="+")
    parser.add_argument("--shard", type=parse_shard, default=(1, 1))
    parser.add_argument("--candidate", action="append", type=Path, default=[])
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--current-envs", type=int, default=64)
    parser.add_argument("--old-envs", type=int, default=32)
    parser.add_argument("--imitation-updates", type=int, default=256)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if min(args.episodes, args.rounds, args.current_envs, args.old_envs, args.imitation_updates) < 1 or not 0 <= args.seed < 10_000:
        parser.error("counts must be positive and --seed must be in [0, 10000)")
    if args.action == "fork" and (args.courses or args.candidate or args.shard != (1, 1)):
        parser.error("fork uses its fixed course set and no candidates or shards")
    if args.action == "fork" and not args.smoke and args.rounds % len(ANCHORS):
        parser.error("--rounds must be a multiple of four for equal old-speed quotas")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if args.run_dir.resolve() in (args.out.resolve(), *args.out.resolve().parents):
        parser.error("use an output folder outside the source run")
    torch.set_num_threads(1)
    launch = read_json(args.run_dir / "launch.json")
    source = launch["identity"]
    fingerprint = configuration_hash(launch["experiment"], launch["curriculum"])
    if source["configuration_sha256"] != fingerprint or source["smoke"]:
        raise ValueError("Use an intact Course 19 full-run manifest")
    if source["code"] != code_identity():
        raise ValueError(f"Diagnostic code differs from source run provenance. {ORIGINAL_CODE_HINT}")
    accepted, accepted_hash = checkpoint_from_run(args.run_dir / "last_accepted.pt", source)
    states, hashes = {"last_accepted": accepted}, {"last_accepted": accepted_hash}
    if args.action != "fork":
        states["last"], hashes["last"] = checkpoint_from_run(args.run_dir / "last.pt", source)
    for i, path in enumerate(args.candidate, 1):
        model, digest = model_blob(path)
        if model.get("schema") != BRANCH_SCHEMA or model["source_sha256"] != accepted_hash or model["configuration_sha256"] != fingerprint or model["smoke"] != args.smoke:
            raise ValueError(f"Candidate checkpoint cannot be compared with this source: {path}")
        name = f"candidate_{i}_{path.stem}"
        states[name], hashes[name] = model, digest
    seeds = seeds_for(args, launch["experiment"])
    identity = {"action": args.action, "checkpoints": hashes, "smoke": args.smoke,
                "device": args.device, "torch": str(torch.__version__), "seeds": list(seeds),
                "configuration_sha256": fingerprint, "runner_sha256": file_sha256(__file__)}
    with native_api() as api:
        factory = CourseFactory(api, launch["experiment"], launch["curriculum"], args.device)
        if args.action == "fork":
            fork(args, factory, identity, accepted, seeds)
        else:
            sweep(args, factory, identity, states, seeds)


if __name__ == "__main__":
    main()
