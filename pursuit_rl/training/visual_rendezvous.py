"""DAgger and on-policy PPO for visual rendezvous with CTBR actions.

The actor observes monocular detector features and its own delayed state; the
critic observes a privileged simulator state.  Rewards and target success use
the true simulator target, which is reward-only information.
"""

from copy import deepcopy
from io import BytesIO
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from pursuit_rl.artifacts.io import write_json
from pursuit_rl.curriculum.controllers import baseline_for, teacher_for
from pursuit_rl.curriculum.visual_rendezvous import (
    ACTION_DIM,
    CRITIC_DIM,
    OBSERVATION_DIM,
    SCHEMA,
)
from pursuit_rl.evaluation.pairing import match_episode_rows
from pursuit_rl.learning.buffers import TensorRolloutBuffer
from pursuit_rl.learning.ppo import AsymmetricPPO
from pursuit_rl.simulation.rescue_control import action_to_ctbr
from pursuit_rl.training.task_conditioned import (
    DAggerReplay,
    cpu_state,
    fit_imitation,
    initial_state_hash,
    selected_indices,
    summarize_rows,
)


def model_configuration(experiment):
    config = deepcopy(experiment["model"])
    config.update(
        action_dim=ACTION_DIM,
        exploration_rho=0.0,
        exploration_memory_start=0,
    )
    return config


def _teacher_label(task, teacher, visual):
    if visual:
        return task.visual_pd()
    velocity = teacher(task)
    return action_to_ctbr(task.native.plant, velocity, task.native.profile)


@torch.no_grad()
def collect_dagger_visual(
    model, task, teacher_configuration, beta, stride, max_samples, smoke_steps=None
):
    visual_teacher = bool(teacher_configuration.get("visual", True))
    teacher = None if visual_teacher else teacher_for(task, teacher_configuration)
    observations, labels = [], []
    gap_mse, gap_abs = [], []
    env = task.native
    stop = min(env.steps, smoke_steps) if smoke_steps is not None else env.steps
    for _ in range(stop):
        observation = task.observe()
        label = _teacher_label(task, teacher, visual_teacher)
        if env.clock % stride == 0 and env.active.any():
            observations.append(observation[env.active].clone())
            labels.append(label[env.active].clone())
        student = model.predict_tensor(observation)
        if env.active.any():
            difference = (student - label)[env.active]
            gap_mse.append(difference.square().mean(dim=1))
            gap_abs.append(difference.abs().mean(dim=0))
        use_teacher = torch.rand(env.n, 1, device=student.device) < beta
        task.step(torch.where(use_teacher, label, student))
        if not env.active.any():
            break
    if not labels:
        raise RuntimeError("DAgger collected no live labels")
    observation, target = torch.cat(observations), torch.cat(labels)
    ids = torch.randperm(len(target), device=observation.device)[:max_samples]
    gap = torch.cat(gap_mse).mean() if gap_mse else torch.tensor(0.0)
    axis_gap = (
        torch.stack(gap_abs).mean(dim=0)
        if gap_abs
        else torch.zeros(ACTION_DIM)
    )
    return (
        observation[ids],
        target[ids],
        {
            "teacher": (
                {"role": "teacher", "method": "visual_pd"}
                if visual_teacher
                else teacher.identity
            ),
            "steps": env.clock,
            "beta": beta,
            "samples": len(ids),
            "action_gap_mse": float(gap),
            "action_gap_abs": [float(value) for value in axis_gap],
        },
    )


def ppo_episode_visual(
    model, task, rollout_steps, smoke_steps=None, bc_data=None, bc_weight=0.0
):
    env = task.native
    stop = min(env.steps, smoke_steps) if smoke_steps is not None else env.steps
    updates, transitions, terminals, metrics = 0, 0, 0, []
    while env.clock < stop and env.active.any():
        length = min(rollout_steps, stop - env.clock)
        buffer = TensorRolloutBuffer(
            length,
            env.n,
            OBSERVATION_DIM,
            CRITIC_DIM,
            model.device,
            diagnostics={"enabled": False},
            action_dim=ACTION_DIM,
        )
        masks = torch.zeros(length, env.n, dtype=torch.bool, device=model.device)
        for k in range(length):
            observation = task.observe()
            critic = task.critic_observe()
            action, raw, logprob, value = model.sample_tensor(observation, critic)
            reward, done, live, _ = task.step(action)
            buffer.obs[k] = observation
            buffer.priv[k] = critic
            buffer.raw[k], buffer.logprob[k], buffer.values[k] = raw, logprob, value
            buffer.reward[k], buffer.terminated[k] = reward, done
            buffer.next_values[k] = model.values_tensor(task.critic_observe())
            masks[k] = live
            terminals += int(done.sum())
            if not env.active.any():
                break
        buffer.terminated[~masks] = True
        buffer.values[~masks] = buffer.next_values[~masks] = 0
        buffer.compute_gae(task.reward_state.gamma, task.reward_state.lam)
        fields = ("obs", "priv", "raw", "logprob", "advantage", "returns")
        data = {field: getattr(buffer, field)[masks] for field in fields}
        if not data["obs"].numel() or any(
            not value.isfinite().all() for value in data.values()
        ):
            raise FloatingPointError("Invalid visual on-policy batch")
        statistics = model.update(
            SimpleNamespace(**data), bc_data=bc_data, bc_weight=bc_weight
        )
        if any(
            not parameter.isfinite().all() for parameter in model.parameters()
        ):
            raise FloatingPointError("Nonfinite visual policy parameters")
        metrics.append(statistics)
        updates += 1
        transitions += len(data["obs"])
    return {
        "updates": updates,
        "transitions": transitions,
        "terminal_events": terminals,
        "episode_steps": env.clock,
        "native_horizon_steps": env.steps,
        "sample_cut_only": env.clock < env.steps and bool(env.active.any()),
        "mean_actor_loss": sum(m["actor_loss"] for m in metrics) / max(1, len(metrics)),
        "mean_critic_loss": sum(m["critic_loss"] for m in metrics) / max(1, len(metrics)),
        "mean_bc_loss": sum(m.get("bc_loss", 0.0) for m in metrics) / max(1, len(metrics)),
    }


@torch.no_grad()
def evaluate_method_visual(
    factory, model, index, seed, count, method, holdout=True, smoke_steps=None
):
    task = factory.make(index, count, seed, holdout=holdout)
    initial = initial_state_hash(task)
    if method == "student":
        controller = None
    elif method == "visual_pd":
        controller = None
    elif method == "goal_pd":
        controller = baseline_for(task, method, factory.experiment["baselines"])
    else:
        raise ValueError(f"Unknown visual evaluation method: {method}")
    stop = min(task.native.steps, smoke_steps) if smoke_steps is not None else task.native.steps
    for _ in range(stop):
        if method == "student":
            action = model.predict_tensor(task.observe())
        elif method == "visual_pd":
            action = task.visual_pd()
        else:
            velocity = controller(task)
            action = action_to_ctbr(
                task.native.plant, velocity, task.native.profile
            )
        task.step(action)
        if not task.native.active.any():
            break
    rows = [
        {**row, "seed": seed, "slot": slot}
        for slot, row in enumerate(task.cases())
    ]
    return {
        "initial_state_sha256": initial,
        "controller": (
            {"role": "student", "runtime_pd": False}
            if method == "student"
            else {"role": "baseline", "method": method}
        ),
        "complete_episodes": smoke_steps is None,
        "episodes": rows,
        "summary": summarize_rows(rows, task.native.steps * task.native.dt),
    }


def development_visual(factory, model, index, smoke_steps=None):
    settings = factory.experiment["evaluation"]["development"]
    rows = []
    for seed in settings["seeds"]:
        record = evaluate_method_visual(
            factory,
            model,
            index,
            seed,
            settings["episodes_per_seed"],
            "student",
            holdout=False,
            smoke_steps=smoke_steps,
        )
        rows.extend(record["episodes"])
    course = factory.courses[index]
    return summarize_rows(rows, factory.api.duration(course.stage, course.level))


def save_checkpoint(path, model, replay, progress, identity):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(
        {
            "schema": SCHEMA,
            "identity": identity,
            "model_config": model.config,
            "model": cpu_state(model.state_dict()),
            "actor_optimizer": cpu_state(model.actor_optimizer.state_dict()),
            "critic_optimizer": cpu_state(model.critic_optimizer.state_dict()),
            "replay": replay.data,
            "progress": deepcopy(progress),
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": (
                [state.cpu() for state in torch.cuda.get_rng_state_all()]
                if torch.cuda.is_available()
                else []
            ),
            "observation_dim": OBSERVATION_DIM,
            "critic_dim": CRITIC_DIM,
            "action_dim": ACTION_DIM,
            "visual": True,
            "runtime_pd": False,
        },
        temporary,
    )
    temporary.replace(path)
    if path.name == "last.pt":
        progress_path = path.parent / "progress.json"
        temporary_json = progress_path.with_suffix(".tmp")
        temporary_json.write_text(
            json.dumps(progress, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        temporary_json.replace(progress_path)


def load_checkpoint(path, model, replay, identity):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (
        saved.get("schema") != SCHEMA
        or saved.get("identity") != identity
        or saved.get("observation_dim") != OBSERVATION_DIM
        or saved.get("critic_dim") != CRITIC_DIM
        or saved.get("action_dim") != ACTION_DIM
    ):
        raise ValueError("Checkpoint does not match visual rendezvous code/config/seed")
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




@torch.no_grad()
def collect_critic_returns(factory, index, count, seed, teacher_configuration):
    """Roll out the configured teacher and compute Monte-Carlo value targets."""
    task = factory.make(index, count, seed, holdout=False)
    visual_teacher = bool(teacher_configuration.get("visual", True))
    teacher = None if visual_teacher else teacher_for(task, teacher_configuration)
    states, rewards = [], []
    for _ in range(task.native.steps):
        states.append(task.critic_observe())
        label = _teacher_label(task, teacher, visual_teacher)
        reward, _, _, _ = task.step(label)
        rewards.append(reward)
    running = torch.zeros(
        task.n, dtype=rewards[0].dtype, device=rewards[0].device
    )
    returns = []
    for reward in reversed(rewards):
        running = reward + task.reward_state.gamma * running
        returns.append(running)
    returns.reverse()
    observations = torch.stack(states).transpose(0, 1).reshape(-1, CRITIC_DIM)
    targets = torch.stack(returns).transpose(0, 1).reshape(-1)
    return observations, targets


def pretrain_critic(model, observations, targets, updates, batch_size):
    """Supervised critic warm start on discounted teacher returns."""
    losses = []
    model.critic.train()
    for _ in range(updates):
        ids = torch.randint(
            0, len(targets), (min(batch_size, len(targets)),),
            device=model.device,
        )
        prediction = model.critic(observations[ids]).squeeze(-1)
        loss = F.huber_loss(prediction, targets[ids])
        model.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.critic.parameters(), model.config["max_grad_norm"]
        )
        model.critic_optimizer.step()
        losses.append(float(loss.detach()))
    return {
        "updates": updates,
        "samples": int(len(targets)),
        "huber": sum(losses) / max(1, len(losses)),
    }


def train_visual(
    factory,
    out,
    identity,
    seed,
    resume=False,
    through_level=None,
    smoke_steps=None,
):
    cfg = factory.experiment
    training = cfg["training"]
    torch.manual_seed(seed)
    model = AsymmetricPPO(
        OBSERVATION_DIM,
        CRITIC_DIM,
        model_configuration(cfg),
        device=factory.device,
    )
    replay = DAggerReplay(training["replay_capacity_per_course"])
    progress = {
        "seed": seed,
        "next_level": 0,
        "next_round": 0,
        "completed": [],
        "passed": [],
        "checks": [],
        "warnings": [],
        "scenario_counter": 0,
        "consecutive_passes": 0,
        "status": "training",
        "retention_reference": {},
        "bc_completed": [],
        "bc_target_reached": [],
        "bc_checks": [],
        "critic_pretrained": [],
        "critic_pretrain": [],
    }
    out = Path(out)
    if resume:
        progress = load_checkpoint(out / "last.pt", model, replay, identity)
        for key in (
            "bc_completed",
            "bc_target_reached",
            "bc_checks",
            "critic_pretrained",
            "critic_pretrain",
        ):
            progress.setdefault(key, [])
    elif (out / "last.pt").exists():
        raise ValueError("Output already has a run; use --resume or a new directory")
    if not resume:
        save_checkpoint(out / "initial.pt", model, replay, progress, identity)

    last_level = len(factory.courses) if through_level is None else through_level
    if not 1 <= last_level <= len(factory.courses):
        raise ValueError("--through-level is outside the configured curriculum")

    def scenario_seed():
        progress["scenario_counter"] += 1
        return 10_000_000 + seed * 1_000_000 + progress["scenario_counter"]

    for index in range(progress["next_level"], last_level):
        course = factory.courses[index]
        start_round = progress["next_round"] if index == progress["next_level"] else 0
        passed = False

        critic_episodes = int(training.get("critic_pretrain_episodes", 0))
        if index not in progress["critic_pretrained"] and critic_episodes > 0:
            started = perf_counter()
            critic_observations, critic_targets = collect_critic_returns(
                factory, index, critic_episodes, scenario_seed(), cfg["teacher"]
            )
            record = {
                "level": index + 1,
                "name": course.name,
                "teacher": (
                    "visual_pd"
                    if cfg["teacher"].get("visual", True)
                    else {
                        "method": cfg["teacher"].get("reach_method", "goal_pd"),
                        "privileged": bool(cfg["teacher"].get("privileged", False)),
                    }
                ),
                **pretrain_critic(
                    model,
                    critic_observations,
                    critic_targets,
                    int(training.get("critic_pretrain_updates", 0)),
                    int(training.get("critic_pretrain_batch_size", 256)),
                ),
                "seconds": perf_counter() - started,
            }
            progress["critic_pretrain"].append(record)
            progress["critic_pretrained"].append(index)
            save_checkpoint(out / "last.pt", model, replay, progress, identity)
            print(
                "CRITIC_PRETRAIN",
                course.name,
                record["updates"],
                "huber",
                round(record["huber"], 4),
                "seconds",
                round(record["seconds"], 2),
                flush=True,
            )

        bc_rounds = int(training.get("bc_pretrain_rounds", 0))
        bc_target = float(training.get("bc_target_success", 0.0))
        bc_reached = index in progress["bc_target_reached"]
        if index not in progress["bc_completed"] and bc_rounds > 0:
            for bc_round in range(bc_rounds):
                started = perf_counter()
                indices = selected_indices(factory, index, progress["completed"])
                dagger_records = []
                for replay_index in indices:
                    count = (
                        training["parallel_envs"]
                        if replay_index == index
                        else training["retention_envs"]
                    )
                    task = factory.make(replay_index, count, scenario_seed())
                    observations, labels, record = collect_dagger_visual(
                        model,
                        task,
                        cfg["teacher"],
                        1.0,
                        training["label_stride"],
                        training["max_labels_per_rollout"],
                        smoke_steps,
                    )
                    replay.add(replay_index, observations, labels)
                    dagger_records.append({"course": replay_index + 1, **record})
                imitation = fit_imitation(
                    model,
                    replay,
                    index,
                    training,
                    int(training.get("bc_pretrain_updates", 512)),
                )
                score = development_visual(factory, model, index, smoke_steps)
                record = {
                    "level": index + 1,
                    "name": course.name,
                    "phase": "bc",
                    "round": bc_round + 1,
                    "dagger": dagger_records,
                    "imitation": imitation,
                    "development": score,
                    "bc_target_success": bc_target,
                    "seconds": perf_counter() - started,
                }
                progress["bc_checks"].append(record)
                progress["next_level"], progress["next_round"] = index, 0
                save_checkpoint(out / "last.pt", model, replay, progress, identity)
                print(
                    "BC_ROUND",
                    course.name,
                    bc_round + 1,
                    "success",
                    score["success_rate"],
                    "target",
                    bc_target,
                    "seconds",
                    round(record["seconds"], 2),
                    flush=True,
                )
                if score["success_rate"] >= bc_target:
                    bc_reached = True
                    if index not in progress["bc_target_reached"]:
                        progress["bc_target_reached"].append(index)
                    break
            progress["bc_completed"].append(index)
            save_checkpoint(out / "last.pt", model, replay, progress, identity)

        if bool(training.get("bc_require_target", False)) and not bc_reached:
            progress["status"] = "bc_gate_not_met"
            save_checkpoint(out / "last.pt", model, replay, progress, identity)
            print(
                "BC_GATE_NOT_MET",
                course.name,
                "target",
                bc_target,
                flush=True,
            )
            break
        if training.get("mode") == "bc_only":
            if index not in progress["completed"]:
                progress["completed"].append(index)
            progress["next_level"] = index + 1
            progress["next_round"] = 0
            save_checkpoint(out / "last.pt", model, replay, progress, identity)
            print("BC_ONLY_COMPLETE", course.name, flush=True)
            continue

        for round_index in range(start_round, training["max_rounds_per_level"]):
            started = perf_counter()
            indices = selected_indices(factory, index, progress["completed"])
            dagger_records, ppo_records = [], []
            for replay_index in indices:
                count = (
                    training["parallel_envs"]
                    if replay_index == index
                    else training["retention_envs"]
                )
                task = factory.make(replay_index, count, scenario_seed())
                beta = max(
                    training["teacher_mix_min"],
                    training["teacher_mix_decay"] ** round_index,
                )
                observations, labels, record = collect_dagger_visual(
                    model,
                    task,
                    cfg["teacher"],
                    beta,
                    training["label_stride"],
                    training["max_labels_per_rollout"],
                    smoke_steps,
                )
                replay.add(replay_index, observations, labels)
                dagger_records.append({"course": replay_index + 1, **record})
            amount = max(
                training["minimum_imitation_updates"],
                round(
                    training["imitation_updates"]
                    * training["imitation_update_decay"] ** round_index
                ),
            )
            imitation = fit_imitation(model, replay, index, training, amount)
            if training["mode"] == "dagger_ppo":
                bc_weight = float(training.get("bc_aux_weight", 0.0))
                bc_data = None
                if bc_weight > 0 and index in replay.data:
                    bc_observations, bc_labels = replay.sample(
                        int(training.get("bc_aux_batch_size", 512)),
                        index,
                        training["current_replay_fraction"],
                    )
                    bc_data = (
                        bc_observations.to(model.device),
                        bc_labels.to(model.device),
                    )
                for replay_index in indices:
                    count = (
                        training["parallel_envs"]
                        if replay_index == index
                        else training["retention_envs"]
                    )
                    task = factory.make(replay_index, count, scenario_seed())
                    ppo_records.append(
                        {
                            "course": replay_index + 1,
                            **ppo_episode_visual(
                                model,
                                task,
                                training["rollout_steps"],
                                smoke_steps,
                                bc_data=bc_data,
                                bc_weight=bc_weight,
                            ),
                        }
                    )
            record = {
                "level": index + 1,
                "name": course.name,
                "round": round_index + 1,
                "dagger": dagger_records,
                "imitation": imitation,
                "ppo": ppo_records,
            }
            check = (
                (round_index + 1) % training["check_every_rounds"] == 0
                or round_index + 1 == training["max_rounds_per_level"]
            )
            if check:
                score = development_visual(factory, model, index, smoke_steps)
                safe = (
                    score["boundary_exits"]
                    == score["spacing_safety_stops"]
                    == score["envelope_stops"]
                    == 0
                )
                ok = (
                    safe
                    and score["success_rate"]
                    >= cfg["evaluation"]["minimum_success_rate"]
                )
                progress["consecutive_passes"] = (
                    progress["consecutive_passes"] + 1 if ok else 0
                )
                record["development"] = score
                record["retention_checked_levels"] = [
                    old + 1 for old in indices[1:]
                ]
                for old in indices[1:]:
                    previous = development_visual(factory, model, old, smoke_steps)
                    baseline = progress["retention_reference"].get(str(old), {})
                    success_drop = baseline.get("successes", 0) - previous.get(
                        "successes", 0
                    )
                    p95_increase = previous.get(
                        "median_path_error_p95_m", 0
                    ) - baseline.get(
                        "median_path_error_p95_m",
                        previous.get("median_path_error_p95_m", 0),
                    )
                    regression = (
                        success_drop > cfg["evaluation"]["max_old_success_drop"]
                        or p95_increase
                        > cfg["evaluation"]["max_old_p95_increase_m"]
                    )
                    if (
                        regression
                        or previous["success_rate"]
                        < cfg["evaluation"]["minimum_success_rate"]
                        or any(
                            previous[k]
                            for k in (
                                "boundary_exits",
                                "spacing_safety_stops",
                                "envelope_stops",
                            )
                        )
                    ):
                        warning = {
                            "at_level": index + 1,
                            "round": round_index + 1,
                            "old_level": old + 1,
                            "metrics": previous,
                            "accepted_reference": baseline,
                            "success_drop": success_drop,
                            "p95_increase_m": p95_increase,
                        }
                        progress["warnings"].append(warning)
                        print("RETENTION_WARNING", warning, flush=True)
                passed = (
                    progress["consecutive_passes"]
                    >= cfg["evaluation"]["consecutive_passing_checks"]
                )
            record["seconds"] = perf_counter() - started
            progress["checks"].append(record)
            progress["next_level"], progress["next_round"] = index, round_index + 1
            if passed:
                progress["completed"].append(index)
                progress["passed"].append(index)
                progress["retention_reference"][str(index)] = record["development"]
                progress["next_level"], progress["next_round"] = index + 1, 0
                progress["consecutive_passes"] = 0
            print(
                "ROUND",
                course.name,
                round_index + 1,
                "passed",
                passed,
                "seconds",
                round(record["seconds"], 2),
                flush=True,
            )
            save_checkpoint(out / "last.pt", model, replay, progress, identity)
            if passed:
                save_checkpoint(
                    out / "last_accepted.pt", model, replay, progress, identity
                )
                break
        if not passed:
            progress["status"] = "stopped_at_current_gate"
            save_checkpoint(out / "last.pt", model, replay, progress, identity)
            break
    else:
        if training.get("mode") == "bc_only":
            progress["status"] = "bc_only_complete"
        else:
            progress["status"] = (
                "complete" if last_level == len(factory.courses) else "stopped_at_requested_level"
            )
        save_checkpoint(out / "last.pt", model, replay, progress, identity)
    return progress


def paired(a, b):
    pairs = match_episode_rows(a, b)
    return {
        "episodes": len(pairs),
        "student_only_successes": sum(
            x["success"] and not y["success"] for x, y in pairs
        ),
        "baseline_only_successes": sum(
            y["success"] and not x["success"] for x, y in pairs
        ),
        "both_successes": sum(x["success"] and y["success"] for x, y in pairs),
    }


def evaluate_visual(args, factory, fingerprint, code):
    checkpoint_bytes = args.checkpoint.read_bytes()
    saved = torch.load(
        BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True
    )
    if (
        saved.get("schema") != SCHEMA
        or saved["identity"]["configuration_sha256"] != fingerprint
    ):
        raise ValueError("Checkpoint and resolved visual experiment differ")
    if saved["identity"]["code"] != code:
        raise ValueError("Evaluation code differs from checkpoint provenance")
    if saved["identity"]["smoke"]:
        raise ValueError("Smoke checkpoints cannot be reported as full experiments")
    model = AsymmetricPPO(
        OBSERVATION_DIM,
        CRITIC_DIM,
        saved["model_config"],
        device=args.device,
        create_optimizers=False,
    )
    model.load_state_dict(saved["model"])
    model.eval()
    split = factory.experiment["evaluation"][args.split]
    levels = getattr(args, "levels", None)
    selected = set(levels) if levels else None
    indices = [
        course.index
        for course in factory.courses
        if selected is None or course.index + 1 in selected
    ]
    if not indices:
        raise ValueError("No courses selected by --levels")
    methods = ["student", "visual_pd", "goal_pd"]
    identity = {
        "checkpoint_sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
        "configuration_sha256": fingerprint,
        "split": args.split,
        "methods": methods,
        "device": args.device,
        "code": code,
        "training_seed": saved["identity"]["seed"],
        "training_status": saved["progress"]["status"],
        "passed_course_count": len(saved["progress"]["passed"]),
        "levels": [index + 1 for index in indices],
        "torch_version": str(torch.__version__),
    }
    jobs = [(index, seed) for index in indices for seed in split["seeds"]]
    for index, seed in jobs:
        course = factory.courses[index]
        path = args.out / "rounds" / course.name / f"{seed}.json"
        if path.exists():
            existing = json.loads(path.read_text())
            if existing["identity"] != identity:
                raise ValueError(f"Existing evaluation identity differs: {path}")
            continue
        records = {}
        for method in methods:
            records[method] = evaluate_method_visual(
                factory,
                model,
                index,
                seed,
                split["episodes_per_seed"],
                method,
                holdout=args.split == "holdout",
            )
            print(
                "EVALUATED",
                course.name,
                seed,
                method,
                records[method]["summary"]["success_rate"],
                flush=True,
            )
        if len(
            {record["initial_state_sha256"] for record in records.values()}
        ) != 1:
            raise RuntimeError("Paired controllers received different initial scenarios")
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(
            path,
            {
                "identity": identity,
                "course": course.name,
                "family": course.family,
                "horizon_s": factory.api.duration(course.stage, course.level),
                "seed": seed,
                "methods": records,
            },
        )
    output, missing, grouped = {}, [], {}
    for index in indices:
        course = factory.courses[index]
        rows = {}
        for seed in split["seeds"]:
            path = args.out / "rounds" / course.name / f"{seed}.json"
            if not path.exists():
                missing.append([course.name, seed])
                continue
            record = json.loads(path.read_text())
            if record["identity"] != identity:
                raise ValueError("Cannot aggregate different experiment identities")
            for method, value in record["methods"].items():
                rows.setdefault(method, []).extend(value["episodes"])
        if rows:
            output[course.name] = {
                "family": course.family,
                "methods": {
                    method: summarize_rows(
                        values, factory.api.duration(course.stage, course.level)
                    )
                    for method, values in rows.items()
                },
                "paired": {
                    method: paired(rows["student"], values)
                    for method, values in rows.items()
                    if method != "student"
                },
            }
            for method, values in rows.items():
                aggregate = grouped.setdefault(course.family, {}).setdefault(
                    method, {"episodes": 0, "successes": 0}
                )
                aggregate["episodes"] += len(values)
                aggregate["successes"] += sum(row["success"] for row in values)
    for family in grouped.values():
        for value in family.values():
            value["success_rate"] = value["successes"] / value["episodes"]
    write_json(
        args.out / "comparison.json",
        {
            "identity": identity,
            "complete": not missing,
            "missing": missing,
            "by_task": grouped,
            "courses": output,
        },
    )
