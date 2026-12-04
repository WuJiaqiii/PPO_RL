"""Alternating DAgger and genuine on-policy PPO, with full-episode persistence."""

from copy import deepcopy
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from pursuit_rl.curriculum.controllers import baseline_for, teacher_for
from pursuit_rl.curriculum.task_conditioned import OBSERVATION_DIM, SCHEMA
from pursuit_rl.learning.buffers import TensorRolloutBuffer
from pursuit_rl.learning.ppo import AsymmetricPPO


def model_configuration(experiment):
    config = deepcopy(experiment["model"])
    config.update(action_dim=3, exploration_rho=0., exploration_memory_start=0)
    return config


class DAggerReplay:
    """Bounded CPU storage per course; old labels never enter a PPO return."""
    def __init__(self, capacity_per_course):
        self.capacity = capacity_per_course
        self.data = {}

    def add(self, index, observations, labels):
        observations, labels = observations.detach().cpu(), labels.detach().cpu()
        if index in self.data:
            previous = self.data[index]
            observations = torch.cat((previous[0], observations))
            labels = torch.cat((previous[1], labels))
        selected = torch.randperm(len(labels))[:self.capacity]
        self.data[index] = (observations[selected], labels[selected])

    def sample(self, size, current, current_fraction):
        others = sorted(set(self.data) - {current})
        count = round(size * current_fraction) if others else size
        keys = [current] * count
        if others:
            keys.extend(others[int(i)] for i in torch.randint(len(others), (size - count,)))
        grouped = {}
        for key in keys:
            grouped[key] = grouped.get(key, 0) + 1
        observations, labels = [], []
        for key, amount in grouped.items():
            o, y = self.data[key]
            ids = torch.randint(len(y), (amount,))
            observations.append(o[ids])
            labels.append(y[ids])
        return torch.cat(observations), torch.cat(labels)


def fit_imitation(model, replay, current, training, updates):
    original_lr = model.actor_optimizer.param_groups[0]["lr"]
    model.actor_optimizer.param_groups[0]["lr"] = training["imitation_lr"]
    losses = []
    try:
        for _ in range(updates):
            obs, target = replay.sample(training["imitation_batch_size"], current, training["current_replay_fraction"])
            obs, target = obs.to(model.device), target.to(model.device)
            loss = F.mse_loss(torch.tanh(model.actor(obs)), target)
            model.actor_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.actor.parameters(), model.config["max_grad_norm"], error_if_nonfinite=True)
            model.actor_optimizer.step()
            losses.append(float(loss.detach()))
    finally:
        model.actor_optimizer.param_groups[0]["lr"] = original_lr
    return {"updates": updates, "mse": sum(losses) / max(1, len(losses))}


@torch.no_grad()
def collect_dagger(model, task, teacher_configuration, beta, stride, max_samples, smoke_steps=None):
    teacher = teacher_for(task, teacher_configuration)
    observations, labels = [], []
    env = task.native
    stop = min(env.steps, smoke_steps) if smoke_steps is not None else env.steps
    for _ in range(stop):
        obs = task.observe()
        label = teacher(task)
        if env.clock % stride == 0 and env.active.any():
            observations.append(obs[env.active].clone())
            labels.append(label[env.active].clone())
        student = model.predict_tensor(obs)
        use_teacher = torch.rand(env.n, 1, device=student.device) < beta
        task.step(torch.where(use_teacher, label, student))
        if not env.active.any():
            break
    if not labels:
        raise RuntimeError("DAgger collected no live teacher labels")
    obs, target = torch.cat(observations), torch.cat(labels)
    ids = torch.randperm(len(target), device=obs.device)[:max_samples]
    return obs[ids], target[ids], {"teacher": teacher.identity, "steps": env.clock, "beta": beta, "samples": len(ids)}


def ppo_episode(model, task, rollout_steps, smoke_steps=None):
    """Keep this environment across updates until its real terminal/deadline.

    Each segment is sampled by the current model, updated once, then discarded.
    Dead-slot padding is masked before optimization. Sampling boundaries retain
    their value bootstrap; task deadlines are finite-horizon terminals.
    """
    env = task.native
    stop = min(env.steps, smoke_steps) if smoke_steps is not None else env.steps
    updates, transitions, terminals, metrics = 0, 0, 0, []
    while env.clock < stop and env.active.any():
        length = min(rollout_steps, stop - env.clock)
        buffer = TensorRolloutBuffer(length, env.n, OBSERVATION_DIM, OBSERVATION_DIM,
                                     model.device, diagnostics={"enabled": False})
        masks = torch.zeros(length, env.n, dtype=torch.bool, device=model.device)
        for k in range(length):
            obs = task.observe()
            action, raw, lp, value = model.sample_tensor(obs, obs)
            reward, done, live, _ = task.step(action)
            buffer.obs[k] = buffer.priv[k] = obs
            buffer.raw[k], buffer.logprob[k], buffer.values[k] = raw, lp, value
            buffer.reward[k], buffer.terminated[k] = reward, done
            buffer.next_values[k] = model.values_tensor(task.observe())
            masks[k] = live
            terminals += int(done.sum())
            if not env.active.any():
                break
        # Unvisited padded rows are terminal zero rows, so GAE cannot leak
        # values through them. Active rows remain ordered within each slot.
        buffer.terminated[~masks] = True
        buffer.values[~masks] = buffer.next_values[~masks] = 0
        buffer.compute_gae(task.reward_state.gamma, task.reward_state.lam)
        fields = ("obs", "priv", "raw", "logprob", "advantage", "returns")
        data = {field: getattr(buffer, field)[masks] for field in fields}
        if not data["obs"].numel() or any(not value.isfinite().all() for value in data.values()):
            raise FloatingPointError("Invalid on-policy batch")
        statistics = model.update(SimpleNamespace(**data))
        if any(not parameter.isfinite().all() for parameter in model.parameters()):
            raise FloatingPointError("Nonfinite parameters after PPO")
        metrics.append(statistics)
        updates += 1
        transitions += len(data["obs"])
    return {"updates": updates, "transitions": transitions, "terminal_events": terminals,
            "episode_steps": env.clock, "native_horizon_steps": env.steps,
            "sample_cut_only": env.clock < env.steps and bool(env.active.any()),
            "mean_actor_loss": sum(m["actor_loss"] for m in metrics) / max(1, len(metrics)),
            "mean_critic_loss": sum(m["critic_loss"] for m in metrics) / max(1, len(metrics))}


def initial_state_hash(task):
    from hashlib import sha256
    env = task.native
    state = sha256()
    for name, value in (("route", env.pos), ("wind", env.wind), ("delay", env.delays),
                        ("position", env.vehicle.pos), ("velocity", env.vehicle.vel),
                        ("rotation", env.vehicle.rot), ("scale", env.scale),
                        *((name, getattr(env.vehicle, name)) for name in
                          ("drag", "tau_rate", "tau_thrust", "mass_ratio", "thrust", "rate"))):
        state.update(name.encode())
        state.update(value.detach().cpu().contiguous().numpy().tobytes())
    return state.hexdigest()


def summarize_rows(rows, horizon):
    result = {"episodes": len(rows), "successes": sum(r["success"] for r in rows)}
    result["success_rate"] = result["successes"] / max(1, len(rows))
    for key in ("boundary_exit", "spacing_safety_stop", "envelope_stop"):
        result[key + "s"] = sum(r[key] for r in rows)
    for key in ("arrival_time_s", "terminal_speed_mps", "path_error_p95_m",
                "fraction_in_spacing_band", "fraction_within_position_tolerance", "return"):
        values = [r[key] for r in rows if r.get(key) is not None]
        if values:
            result["median_" + key] = median(values)
    if any("arrival_time_s" in row for row in rows):
        result["mean_time_with_failures_at_deadline_s"] = sum(
            r.get("arrival_time_s") if r["success"] else horizon for r in rows
        ) / len(rows)
    return result


@torch.no_grad()
def evaluate_method(factory, model, index, seed, count, method, smoke_steps=None):
    task = factory.make(index, count, seed, holdout=True)
    initial = initial_state_hash(task)
    controller = None if method == "student" else baseline_for(task, method, factory.experiment["baselines"])
    stop = min(task.native.steps, smoke_steps) if smoke_steps is not None else task.native.steps
    for _ in range(stop):
        action = model.predict_tensor(task.observe()) if controller is None else controller(task)
        task.step(action)
        if not task.native.active.any():
            break
    rows = [{**row, "seed": seed, "slot": i} for i, row in enumerate(task.cases())]
    return {"initial_state_sha256": initial, "controller": {"role": "student", "runtime_pd": False} if controller is None else controller.identity,
            "complete_episodes": smoke_steps is None, "episodes": rows,
            "summary": summarize_rows(rows, task.native.steps * task.native.dt)}


def development(factory, model, index, smoke_steps=None):
    settings = factory.experiment["evaluation"]["development"]
    rows = []
    for seed in settings["seeds"]:
        record = evaluate_method(factory, model, index, seed, settings["episodes_per_seed"], "student", smoke_steps)
        rows.extend(record["episodes"])
    course = factory.courses[index]
    return summarize_rows(rows, factory.api.duration(course.stage, course.level))


def cpu_state(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: cpu_state(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [cpu_state(item) for item in value]
    return value


def save_checkpoint(path, model, replay, progress, identity):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save({"schema": SCHEMA, "identity": identity, "model_config": model.config,
                "model": cpu_state(model.state_dict()),
                "actor_optimizer": cpu_state(model.actor_optimizer.state_dict()),
                "critic_optimizer": cpu_state(model.critic_optimizer.state_dict()),
                "replay": replay.data, "progress": deepcopy(progress),
                "rng_cpu": torch.get_rng_state(),
                "rng_cuda": [state.cpu() for state in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else [],
                "observation_dim": OBSERVATION_DIM, "runtime_pd": False}, temporary)
    temporary.replace(path)
    if path.name == "last.pt":
        progress_path = path.parent / "progress.json"
        temporary_json = progress_path.with_suffix(".tmp")
        temporary_json.write_text(json.dumps(progress, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        temporary_json.replace(progress_path)


def load_checkpoint(path, model, replay, identity):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("schema") != SCHEMA or saved.get("identity") != identity or saved.get("observation_dim") != OBSERVATION_DIM:
        raise ValueError("Resume checkpoint does not match code, configuration, seed and smoke mode")
    model.load_state_dict(saved["model"])
    model.actor_optimizer.load_state_dict(saved["actor_optimizer"])
    model.critic_optimizer.load_state_dict(saved["critic_optimizer"])
    replay.data = saved["replay"]
    torch.set_rng_state(saved["rng_cpu"])
    if model.device.type == "cuda":
        if not saved["rng_cuda"]:
            raise ValueError("CUDA resume requires saved CUDA RNG states")
        torch.cuda.set_rng_state_all(saved["rng_cuda"])
    return saved["progress"]


def selected_indices(factory, current, completed):
    """Current course plus earlier courses sampled by task family, not just recency."""
    selected = [current]
    earlier = [index for index in completed if index < current]
    for family in ("follow", "reach", "track"):
        candidates = [i for i in earlier if factory.courses[i].family == family]
        if candidates:
            selected.append(candidates[int(torch.randint(len(candidates), (1,)))])
    return selected


def train(factory, out, identity, seed, resume=False, through_level=None, smoke_steps=None, legacy=None):
    cfg = factory.experiment
    training = cfg["training"]
    torch.manual_seed(seed)
    model = AsymmetricPPO(OBSERVATION_DIM, OBSERVATION_DIM, model_configuration(cfg), device=factory.device)
    replay = DAggerReplay(training["replay_capacity_per_course"])
    progress = {"seed": seed, "next_level": 0, "next_round": 0, "completed": [],
                "passed": [], "checks": [], "warnings": [], "scenario_counter": 0,
                "consecutive_passes": 0, "status": "training", "retention_reference": {}}
    out = Path(out)
    if resume:
        progress = load_checkpoint(out / "last.pt", model, replay, identity)
    elif legacy:
        transfer_legacy_actor(model, legacy)
    elif (out / "last.pt").exists():
        raise ValueError("Output already has a run; use --resume or a new directory")
    if not resume:
        save_checkpoint(out / "initial.pt", model, replay, progress, identity)
    last_level = len(factory.courses) if through_level is None else through_level
    if not 1 <= last_level <= len(factory.courses):
        raise ValueError("--through-level is outside the configured curriculum")
    def scenario_seed():
        progress["scenario_counter"] += 1
        # Keep all generated training seeds out of the evaluation seed domain.
        return 10_000_000 + seed * 1_000_000 + progress["scenario_counter"]
    for index in range(progress["next_level"], last_level):
        course = factory.courses[index]
        start_round = progress["next_round"] if index == progress["next_level"] else 0
        passed = False
        for round_index in range(start_round, training["max_rounds_per_level"]):
            started = perf_counter()
            indices = selected_indices(factory, index, progress["completed"])
            dagger_records, ppo_records = [], []
            for replay_index in indices:
                count = training["parallel_envs"] if replay_index == index else training["retention_envs"]
                task = factory.make(replay_index, count, scenario_seed())
                beta = max(training["teacher_mix_min"], training["teacher_mix_decay"] ** round_index)
                observations, labels, record = collect_dagger(model, task, cfg["teacher"], beta,
                    training["label_stride"], training["max_labels_per_rollout"], smoke_steps)
                replay.add(replay_index, observations, labels)
                dagger_records.append({"course": replay_index + 1, **record})
            amount = max(training["minimum_imitation_updates"], round(training["imitation_updates"] * training["imitation_update_decay"] ** round_index))
            imitation = fit_imitation(model, replay, index, training, amount)
            if training["mode"] == "dagger_ppo":
                for replay_index in indices:
                    count = training["parallel_envs"] if replay_index == index else training["retention_envs"]
                    task = factory.make(replay_index, count, scenario_seed())
                    ppo_records.append({"course": replay_index + 1, **ppo_episode(model, task, training["rollout_steps"], smoke_steps)})
            record = {"level": index + 1, "name": course.name, "round": round_index + 1,
                      "dagger": dagger_records, "imitation": imitation, "ppo": ppo_records}
            check = (round_index + 1) % training["check_every_rounds"] == 0 or round_index + 1 == training["max_rounds_per_level"]
            if check:
                score = development(factory, model, index, smoke_steps)
                safe = score["boundary_exits"] == score["spacing_safety_stops"] == score["envelope_stops"] == 0
                ok = safe and score["success_rate"] >= cfg["evaluation"]["minimum_success_rate"]
                progress["consecutive_passes"] = progress["consecutive_passes"] + 1 if ok else 0
                record["development"] = score
                record["retention_checked_levels"] = [old + 1 for old in indices[1:]]
                for old in indices[1:]:
                    previous = development(factory, model, old, smoke_steps)
                    baseline = progress["retention_reference"].get(str(old), {})
                    success_drop = baseline.get("successes", 0) - previous.get("successes", 0)
                    p95_increase = previous.get("median_path_error_p95_m", 0) - baseline.get("median_path_error_p95_m", previous.get("median_path_error_p95_m", 0))
                    regression = success_drop > cfg["evaluation"]["max_old_success_drop"] or p95_increase > cfg["evaluation"]["max_old_p95_increase_m"]
                    if regression or previous["success_rate"] < cfg["evaluation"]["minimum_success_rate"] or any(previous[k] for k in ("boundary_exits", "spacing_safety_stops", "envelope_stops")):
                        warning = {"at_level": index + 1, "round": round_index + 1, "old_level": old + 1,
                                   "metrics": previous, "accepted_reference": baseline,
                                   "success_drop": success_drop, "p95_increase_m": p95_increase}
                        progress["warnings"].append(warning)
                        print("RETENTION_WARNING", warning, flush=True)
                passed = progress["consecutive_passes"] >= cfg["evaluation"]["consecutive_passing_checks"]
            record["seconds"] = perf_counter() - started
            progress["checks"].append(record)
            progress["next_level"], progress["next_round"] = index, round_index + 1
            if passed:
                progress["completed"].append(index)
                progress["passed"].append(index)
                progress["retention_reference"][str(index)] = record["development"]
                progress["next_level"], progress["next_round"] = index + 1, 0
                progress["consecutive_passes"] = 0
            print("ROUND", course.name, round_index + 1, "passed", passed, "seconds", round(record["seconds"], 2), flush=True)
            save_checkpoint(out / "last.pt", model, replay, progress, identity)
            if passed:
                save_checkpoint(out / "last_accepted.pt", model, replay, progress, identity)
                break
        if not passed:
            progress["status"] = "stopped_at_current_gate"
            save_checkpoint(out / "last.pt", model, replay, progress, identity)
            break
    else:
        progress["status"] = "complete" if last_level == len(factory.courses) else "stopped_at_requested_level"
        save_checkpoint(out / "last.pt", model, replay, progress, identity)
    return progress


def transfer_legacy_actor(model, path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("schema") != "cooperative-flight-course-checkpoint-v1" or saved.get("observation_dim") != 28:
        raise ValueError("Legacy initialization requires a 28D cooperative checkpoint")
    state = model.state_dict()
    for key, target in state.items():
        if not key.startswith("actor."):
            continue
        source = saved["model"][key]
        if key == "actor.0.weight":
            if target.shape[0] != source.shape[0]:
                raise ValueError("Legacy and new actor hidden sizes must match")
            target.zero_()
            target[:, :28] = source
        elif target.shape != source.shape:
            raise ValueError("Legacy and new actor hidden sizes must match")
        else:
            target.copy_(source)
    model.load_state_dict(state)
