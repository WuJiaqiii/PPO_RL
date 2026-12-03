"""PPO over bounded corrections to nominal PD for a scheduled straight route."""

import math
from types import SimpleNamespace

import torch

from pursuit_rl.learning.buffers import TensorRolloutBuffer
from pursuit_rl.learning.ppo import AsymmetricPPO


class ResidualPolicy:
    def __init__(self, curriculum, settings, observation_dim):
        model_config = dict(
            curriculum.model_config,
            actor_lr=settings["actor_lr"],
            critic_lr=settings["critic_lr"],
            batch_size=settings["minibatch_size"],
            epochs=settings["epochs"],
            exploration_rho=0.0,
            log_std_init=math.log(settings["initial_std"]),
        )
        self.model = AsymmetricPPO(observation_dim, observation_dim, model_config)
        self.observation_dim = observation_dim
        self.residual_limit_mps = settings["residual_limit_mps"]
        # Zero deterministic residual starts at the nominal PD controller.
        with torch.no_grad():
            self.model.actor[-1].weight.zero_()
            self.model.actor[-1].bias.zero_()

    def correction(self, residual):
        norm = torch.linalg.vector_norm(residual, dim=1, keepdim=True)
        return self.residual_limit_mps * residual / norm.clamp_min(1.0)

    def command(self, env, residual):
        return (self.baseline(env) + self.correction(residual) / env.scale).clamp(-0.99, 0.99)

    def baseline(self, env):
        return env.teacher()

    def training_teacher(self, env):
        return env.teacher(compensate=True)

    def label(self, env, teacher, nominal):
        delta = (teacher - nominal) * env.scale / self.residual_limit_mps
        return delta / torch.linalg.vector_norm(delta, dim=1, keepdim=True).clamp_min(1.0)

    def action(self, env):
        return self.command(env, self.model.predict_tensor(self.observe(env)))

    def observe(self, env):
        return env.observation

    def charged_correction(self, env, residual, command):
        return self.correction(residual)


@torch.no_grad()
def collect_segment(policy, env, settings, decisions):
    model = policy.model
    obs_dim = policy.observe(env).shape[-1]
    steps = min(decisions, env.steps - env.clock)
    buffer = TensorRolloutBuffer(steps, env.n, obs_dim, obs_dim, model.device)
    active_rows = torch.zeros_like(buffer.terminated)
    terminal_count = 0
    for tick in range(steps):
        live = env.active.clone()
        obs = policy.observe(env)
        residual, raw, logprob, value = model.sample_tensor(obs, obs)
        command = policy.command(env, residual)
        correction = policy.charged_correction(env, residual, command)
        env.step(command)

        pos_error = (env.vehicle.pos - env.pos[env.clock]).norm(dim=1)
        vel_error = (env.vehicle.vel - env.vel[env.clock]).norm(dim=1)
        finished = live & ~env.active
        failed = finished & (env.boundary_exits | env.spacing_stops)
        loss = (
            settings["position_error_cost"] * pos_error
            + settings["velocity_error_cost"] * vel_error
            + settings["residual_cost"] * correction.square().sum(dim=1)
        )
        reward = -env.dt * loss - settings["failure_penalty"] * failed
        arrival_bonus = settings.get("arrival_bonus", 0.0)
        if arrival_bonus:
            arrived = finished & (env.arrival_tick >= 0) & ~failed
            reward = reward + arrival_bonus * arrived
        done = live if env.clock == env.steps else finished
        buffer.obs[tick] = obs
        buffer.priv[tick] = obs
        buffer.raw[tick] = raw
        buffer.logprob[tick] = logprob
        buffer.values[tick] = value
        buffer.reward[tick] = torch.where(live, reward, 0.0)
        buffer.terminated[tick] = done
        buffer.next_values[tick] = model.values_tensor(policy.observe(env))
        active_rows[tick] = live
        terminal_count += int(done.sum())
        if not env.active.any():
            break

    gamma = math.exp(-env.dt / settings["discount_time_s"])
    buffer.compute_gae(gamma, settings["gae_lambda"])
    # PPO's action is the sampled latent residual. PD and command decoding
    # are deterministic parts of the environment. Exclude dead-slot padding.
    fields = ("obs", "priv", "raw", "logprob", "advantage", "returns")
    batch = {name: getattr(buffer, name)[active_rows] for name in fields}
    if not len(batch["obs"]) or any(not torch.isfinite(x).all() for x in batch.values()):
        raise RuntimeError("Nonfinite or empty residual PPO rollout")
    return SimpleNamespace(**batch), terminal_count


def train_residual(curriculum, policy, index, seed, settings, emit, smoke=False):
    env = None
    for update in range(1 if smoke else settings["updates"]):
        if env is None or env.clock == env.steps or not env.active.any():
            env = curriculum.environment(index, 4 if smoke else settings["parallel_envs"], seed + update)
            if smoke:
                nominal = env.teacher()
                if not torch.equal(policy.action(env), nominal):
                    raise RuntimeError("Zero residual must reproduce nominal PD")
        batch, terminals = collect_segment(
            policy, env, settings, 12 if smoke else settings["rollout_decisions"]
        )
        stats = policy.model.update(batch)
        if any(not torch.isfinite(w).all() for w in policy.model.parameters()):
            raise RuntimeError("PPO produced nonfinite model parameters")
        emit({"update": update + 1, "transitions": len(batch.obs), "terminal_episodes": terminals, **stats})
