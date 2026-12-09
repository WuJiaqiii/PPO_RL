"""Teacher demonstration and on-policy updates for the virtual route Actor."""

from types import SimpleNamespace

import torch

from pursuit_rl.learning.buffers import TensorRolloutBuffer
from pursuit_rl.learning.ppo import AsymmetricPPO
from pursuit_rl.reference_envelope.navigation import ACTION_DIM, OBS_DIM


def create_route_policy(model_config, device, train=True):
    return AsymmetricPPO(OBS_DIM, OBS_DIM, dict(model_config, action_dim=ACTION_DIM), device,
                         create_optimizers=train)


@torch.no_grad()
def demonstrate(model, task, mix):
    states, labels = [], []
    for _ in range(task.steps):
        obs = task.observations()
        action = task.pd()
        states.append(obs)
        labels.append(action)
        use_teacher = torch.rand((task.count, 1), device=task.device) < mix
        task.step(torch.where(use_teacher, action, model.predict_tensor(obs)))
    return torch.cat(states), torch.cat(labels)


def ppo_update(model, task, settings):
    segments = []
    while task.clock < task.steps:
        length = min(settings["segment_steps"], task.steps - task.clock)
        data = TensorRolloutBuffer(length, task.count, OBS_DIM, OBS_DIM, task.device,
                                   diagnostics={"enabled": False}, action_dim=ACTION_DIM)
        obs = task.observations()
        for k in range(length):
            command, raw, lp, values = model.sample_tensor(obs, obs)
            data.obs[k] = data.priv[k] = obs
            data.raw[k], data.logprob[k], data.values[k] = raw, lp, values
            data.reward[k] = task.step(command)
            data.terminated[k] = task.clock == task.steps
            obs = task.observations()
            data.next_values[k] = model.values_tensor(obs)
        data.compute_gae(settings["gamma"], settings["lam"])
        fields = ("obs", "priv", "raw", "logprob", "advantage", "returns")
        batch = {name: getattr(data, name).flatten(0, 1) for name in fields}
        if any(not bool(torch.isfinite(v).all()) for v in batch.values()):
            raise FloatingPointError("Invalid reference rollout")
        metrics = model.update(SimpleNamespace(**batch))
        if any(not bool(torch.isfinite(p).all()) for p in model.parameters()):
            raise FloatingPointError("Invalid reference policy weights")
        segments.append({key: metrics[key] for key in ("approx_kl", "actor_minibatches", "early_stop")})
    return {"transitions": task.steps * task.count, "segments": segments}
