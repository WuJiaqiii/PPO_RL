"""Independent Gymnasium Pendulum-v1 benchmark. No flight or image interfaces."""

import time, random, shutil
import numpy as np
import torch
from scripts.run_batch02 import write_json, table


def test_return(model, seed, count):
    import gymnasium as gym

    env = gym.make("Pendulum-v1")
    returns = []
    try:
        for i in range(count):
            x, _ = env.reset(seed=seed + i)
            state = None
            total = 0.0
            for t in range(200):
                action, state = model.predict(
                    x, state=state, episode_start=np.array([t == 0]), deterministic=True
                )
                x, reward, terminated, truncated, _ = env.step(action)
                total += reward
                if terminated or truncated:
                    break
            returns.append(float(total))
    finally:
        env.close()
    return returns


def run(folder, arm, seed, blocks, size, short, progress):
    import json
    import gymnasium as gym
    from stable_baselines3 import PPO, SAC, TD3
    from stable_baselines3.common.noise import NormalActionNoise
    from sb3_contrib import RecurrentPPO

    alg, optimizer = arm.split("_")
    cls = dict(PPO=PPO, LSTM=RecurrentPPO, SAC=SAC, TD3=TD3)[alg]
    optim = dict(
        Adam=torch.optim.Adam,
        AdamW=torch.optim.AdamW,
        RMSprop=torch.optim.RMSprop,
        SGD=torch.optim.SGD,
    )[optimizer]
    off = alg in ("SAC", "TD3")
    policy = dict(
        net_arch=[64, 64],
        optimizer_class=optim,
        optimizer_kwargs={"momentum": 0.9} if optimizer == "SGD" else {},
    )
    if alg == "LSTM":
        policy["lstm_hidden_size"] = 64
    kwargs = (
        dict(
            buffer_size=50000,
            learning_starts=64 if short else 1000,
            train_freq=4,
            gradient_steps=1,
            batch_size=64,
        )
        if off
        else dict(n_steps=200, batch_size=50, n_epochs=4)
    )
    if alg == "TD3":
        kwargs["action_noise"] = NormalActionNoise(np.zeros(1), np.full(1, 0.2))
    env = gym.make("Pendulum-v1")
    pointer = folder / "state.json"
    history = []
    if pointer.exists():
        history = json.loads(pointer.read_text())["history"]
        old = folder / str(len(history))
        model = cls.load(old / "model.zip", env=env, device="cpu")
        if off:
            model.load_replay_buffer(old / "buffer.pkl")
    else:
        model = cls(
            "MlpLstmPolicy" if alg == "LSTM" else "MlpPolicy",
            env,
            seed=seed,
            learning_rate=0.0003,
            device="cpu",
            policy_kwargs=policy,
            **kwargs,
        )
    try:
        for block in range(len(history), blocks):
            key = seed * 1000 + block
            random.seed(key)
            np.random.seed(key)
            torch.manual_seed(key)
            # All restarts coincide with 200-step episode boundaries.
            model.set_env(model.get_env(), force_reset=True)
            model.get_env().seed(key)
            model.action_space.seed(key)
            norms = []

            def track(opt, args, kwargs):
                grad = [
                    p.grad.detach().norm()
                    for g in opt.param_groups
                    for p in g["params"]
                    if p.grad is not None
                ]
                if grad:
                    norms.append(torch.stack(grad).norm().item())

            opts = (
                [model.actor.optimizer, model.critic.optimizer]
                if off
                else [model.policy.optimizer]
            )
            hooks = [o.register_step_pre_hook(track) for o in opts]
            start = time.monotonic()
            try:
                model.learn(total_timesteps=size, reset_num_timesteps=False)
            finally:
                elapsed = time.monotonic() - start
                for hook in hooks:
                    hook.remove()
            if not norms or not np.isfinite(norms).all():
                raise FloatingPointError("Invalid gradients")
            val = test_return(model, 301000, 1 if short else 5)
            row = dict(
                arm=arm,
                seed=seed,
                steps=model.num_timesteps,
                block=block + 1,
                seconds=elapsed + (history[-1]["seconds"] if history else 0),
                validation=float(np.mean(val)),
                grad_mean=float(np.mean(norms)),
                grad_p95=float(np.percentile(norms, 95)),
                updates=len(norms),
            )
            logs = model.logger.name_to_value
            for k in (
                "value_loss",
                "approx_kl",
                "critic_loss",
                "actor_loss",
                "entropy_loss",
            ):
                v = logs.get("train/" + k)
                row[k] = None if v is None else float(v)
            history.append(row)
            new = folder / str(len(history))
            new.mkdir(exist_ok=True)
            model.save(new / "model.zip")
            if off:
                model.save_replay_buffer(new / "buffer.pkl")
            table(folder / "curve.csv", history)
            write_json(pointer, dict(history=history))
            if block:
                shutil.rmtree(folder / str(block), ignore_errors=True)
            progress(f"{arm} {seed} block {block+1}/{blocks}")
        test = test_return(model, 401000 if seed < 500 else 501000, 2 if short else 20)
        return dict(
            arm=arm,
            seed=seed,
            steps=model.num_timesteps,
            seconds=history[-1]["seconds"],
            score=float(np.mean(test)),
            episode_returns=test,
        )
    finally:
        model.get_env().close()
