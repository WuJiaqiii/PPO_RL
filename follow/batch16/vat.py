"""Independent V0 adapter. Run with the upstream D-VAT environment, not PPO_RL's torch."""

import argparse, csv, os, sys, math, random
from pathlib import Path
from statistics import mean


def scores(x, y, z):
    """Spherical coordinates, +X forward, 90 deg FoV, 0.5 m setting (D-VAT V-C)."""
    if not all(math.isfinite(v) for v in (x, y, z)):
        raise ValueError("Nonfinite position")
    rho = math.sqrt(x * x + y * y + z * z)
    if x <= 0:
        return (0.0,) * 4
    u = abs(math.atan2(z, math.hypot(x, y))) / (math.pi / 4)
    v = abs(math.atan2(y, x)) / (math.pi / 4)
    d = 2 * abs(rho - 0.5)
    if max(u, v, d) >= 1:
        return (0.0,) * 4
    return 1 - u, 1 - v, 1 - d, 1 - (u + v + d) / 3


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed", type=int, default=369001)
    p.add_argument("--render", action="store_true")
    a = p.parse_args()
    weights = a.weights.resolve()
    out = a.out.resolve()
    if (
        not weights.is_file()
        or not (a.repo / "run_code.py").is_file()
        or a.episodes < 1
    ):
        p.error("Check repo, weights and episodes")
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(a.repo)
    sys.path.insert(0, os.getcwd())
    import numpy as np
    from run_code import SAC, DummyVecEnv, make_env

    # The original Gym vector wrapper resets automatically on done. Save the terminal state before that.
    def create():
        env = make_env(
            rank=0,
            seed=a.seed,
            test=True,
            render=a.render,
            ts=0.05,
            observation_buffer_length=3,
        )()
        step = env.step

        def measured(action):
            obs, reward, done, info = step(action)
            return (
                obs,
                reward,
                done,
                dict(
                    info,
                    xyz=obs["critic"][:3].copy(),
                    target_speed=float(np.linalg.norm(env.unwrapped.vrout)),
                ),
            )

        env.step = measured
        return env

    env = DummyVecEnv([create])
    try:
        model = SAC.load(str(weights), env=env)
        random.seed(a.seed)
        np.random.seed(a.seed)
        obs = env.reset()
        with (out / "episodes.csv").open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "seed",
                    "episode",
                    "steps",
                    "peak_speed",
                    "reward",
                    "Ptheta",
                    "Pphi",
                    "Prho",
                    "Pc",
                ]
            )
            for i in range(a.episodes):
                total = peak = 0.0
                points = []
                while True:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, r, done, infos = env.step(action)
                    peak = max(peak, infos[0]["target_speed"])
                    points.append(scores(*infos[0]["xyz"]))
                    total += float(r[0])
                    if done[0]:
                        break
                avg = list(map(mean, zip(*points)))
                w.writerow([a.seed, i, len(points), peak, total, *avg])
                f.flush()
                print("V0", i + 1, "Pc", avg[-1])
    finally:
        env.close()


if __name__ == "__main__":
    main()
