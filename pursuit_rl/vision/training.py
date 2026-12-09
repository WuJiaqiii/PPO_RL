"""DAgger, on-policy PPO, and paired evaluation for the virtual camera."""

from statistics import mean, median
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from pursuit_rl.evaluation.pairing import match_episode_rows
from pursuit_rl.learning.buffers import TensorRolloutBuffer
from pursuit_rl.learning.ppo import AsymmetricPPO
from pursuit_rl.vision.framing import ACTION_DIM, STATE_DIM, FramingBatch


def create_policy(config, critic_mode, device, train=True):
    obs_dim = config["training"]["history"] * 3
    state_dim = STATE_DIM if critic_mode == "asymmetric" else obs_dim
    model = dict(config["model"], action_dim=ACTION_DIM)
    return AsymmetricPPO(obs_dim, state_dim, model, device=device, create_optimizers=train)


def critic_input(task, mode, obs):
    return task.critic_state() if mode == "asymmetric" else obs


@torch.no_grad()
def collect_dagger(model, task, teacher):
    features, targets = [], []
    for _ in range(task.steps):
        obs = task.observe()
        label = task.pd(teacher)
        features.append(obs)
        targets.append(label)
        mix = torch.rand(task.count, 1, device=task.device) < teacher["mix"]
        task.step(torch.where(mix, label, model.predict_tensor(obs)))
    return torch.cat(features), torch.cat(targets)


def fit_dagger(model, observations, labels, settings):
    # Supervised fitting has its own Adam state; PPO keeps its own moments.
    optimizer = torch.optim.Adam(model.actor.parameters(), lr=settings["imitation_lr"])
    losses = []
    for _ in range(settings["imitation_updates"]):
        batch = torch.randint(len(labels), (settings["imitation_batch_size"],), device=model.device)
        predictions = torch.tanh(model.actor(observations[batch]))
        loss = F.mse_loss(predictions, labels[batch])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.actor.parameters(), model.config["max_grad_norm"],
                                      error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
    return {"labels": len(labels), "updates": len(losses), "mean_mse": mean(losses) if losses else None}


def optimize_ppo(model, task, mode, settings):
    transitions = 0
    diagnostics = []
    while task.clock < task.steps:
        length = min(settings["segment_steps"], task.steps - task.clock)
        obs = task.observe()
        state = critic_input(task, mode, obs)
        data = TensorRolloutBuffer(length, task.count, obs.shape[1], state.shape[1], task.device,
                                   diagnostics={"enabled": False}, action_dim=ACTION_DIM)
        for tick in range(length):
            action, raw, logprob, values = model.sample_tensor(obs, state)
            data.obs[tick], data.priv[tick] = obs, state
            data.raw[tick], data.logprob[tick], data.values[tick] = raw, logprob, values
            data.reward[tick] = task.step(action)
            data.terminated[tick] = task.clock == task.steps
            obs = task.observe()
            state = critic_input(task, mode, obs)
            data.next_values[tick] = model.values_tensor(state)
        data.compute_gae(settings["gamma"], settings["lam"])
        fields = ("obs", "priv", "raw", "logprob", "advantage", "returns")
        batch = {name: getattr(data, name).flatten(0, 1) for name in fields}
        if any(not bool(torch.isfinite(value).all()) for value in batch.values()):
            raise FloatingPointError("Invalid visual-framing rollout")
        metrics = model.update(SimpleNamespace(**batch))
        if any(not bool(parameter.isfinite().all()) for parameter in model.parameters()):
            raise FloatingPointError("Invalid visual-framing policy weights")
        diagnostics.append({key: metrics[key] for key in ("approx_kl", "actor_minibatches", "early_stop")})
        transitions += length * task.count
    return {"transitions": transitions, "segments": diagnostics}


def make_batch(camera, config, course, count, seed, device, smoke=False):
    return FramingBatch(camera, config["scene"], course, count, seed, config["training"]["history"],
                        device, step_limit=8 if smoke else None)


def summarize(rows):
    successes = sum(row["success"] for row in rows)
    errors = [row["error_p95_deg"] for row in rows if row["error_p95_deg"] is not None]
    return {
        "episodes": len(rows), "successes": successes, "success_rate": successes / len(rows),
        "mean_visible_fraction": mean(row["visible_fraction"] for row in rows),
        "mean_centered_fraction": mean(row["centered_fraction"] for row in rows),
        "median_episode_p95_deg": median(errors) if errors else None,
        "mean_longest_loss_s": mean(row["longest_loss_s"] for row in rows),
        "mean_action_change": mean(row["mean_action_change"] for row in rows),
    }


@torch.no_grad()
def evaluate(camera, config, course, model, device, seeds, smoke=False):
    counts = {method: [] for method in ("pd", "student")}
    count = 2 if smoke else config["evaluation"]["episodes_per_seed"]
    for seed in seeds[:1] if smoke else seeds:
        for method, rows in counts.items():
            task = make_batch(camera, config, course, count, seed, device, smoke)
            for _ in range(task.steps):
                action = task.pd(config["teacher"]) if method == "pd" else model.predict_tensor(task.observe())
                task.step(action)
            rows.extend(dict(row, seed=seed, slot=slot) for slot, row in enumerate(task.cases()))
    pairs = match_episode_rows(counts["pd"], counts["student"])
    paired = {"gained": sum(not pd["success"] and actor["success"] for pd, actor in pairs),
              "lost": sum(pd["success"] and not actor["success"] for pd, actor in pairs)}
    return {"methods": {method: summarize(rows) for method, rows in counts.items()},
            "student_vs_pd": paired, "episodes": counts}
