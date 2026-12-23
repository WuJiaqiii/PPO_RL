"""Seeded paths for a stabilized +X filming camera. No future sample reaches the actor."""

import numpy as np


FAMILIES = (
    "retain",
    "surge",
    "turns",
    "climb",
    "stopgo",
    "mixed",
    "load",
    "delay",
    "crossover",
    "shifted",
)


def draw(family, seed, slot, steps):
    # A stable family index keeps draws identical across subsets and controller order.
    rng = np.random.default_rng([seed, FAMILIES.index(family), slot])
    t = np.arange(steps + 1) / 50.0
    hard = family in ("crossover", "shifted")
    loaded = family in ("load", "shifted")
    delayed = family in ("delay", "shifted")
    combo = family in ("mixed", "load", "delay", "crossover", "shifted")
    # Random duration and dwell, continuous speed and acceleration at every join.
    count = int(t[-1] / 2) + 4
    dt = rng.uniform(2.4, 4.2, count) if hard else rng.uniform(3.2, 6.2, count)
    knots = np.r_[0.0, np.cumsum(dt)]
    j = np.searchsorted(knots, t, side="right") - 1
    u = ((t - knots[j]) / dt[j]).clip(0, 1)
    a = (u / 0.84).clip(0, 1)
    mix = a * a * (3 - 2 * a)

    def blend(nodes, w=mix):
        return nodes[j] + (nodes[j + 1] - nodes[j]) * w

    k = len(knots)
    speeds = rng.uniform(1.6, 5.0, k)
    if family == "stopgo":
        speeds[::2] = 0.0
        speeds[1::2] = rng.uniform(3.0, 5.0, len(speeds[1::2]))
    if family in ("turns", "climb", "retain"):
        speeds[:] = (
            rng.uniform(2.0, 3.0) if family == "retain" else rng.uniform(3.3, 4.8)
        )
    if loaded:
        speeds = rng.uniform(3.7, 5.0, k)
    if family == "crossover":
        speeds[::3] = rng.uniform(0.3, 1.0)
    vx = blend(speeds)
    vy = np.zeros_like(t)
    z = np.zeros_like(t)
    if family == "turns" or combo:
        lateral = rng.uniform(0.8, 2.8, k) * rng.choice([-1, 1], k)
        if family in ("turns", "crossover"):
            lateral[::2] = np.abs(lateral[::2])
            lateral[1::2] = -np.abs(lateral[1::2])
        vy = blend(lateral)
    if family == "climb" or combo:
        # Quintic altitude joins have zero vertical velocity and acceleration.
        height = rng.uniform(-2.3, 2.3, k)
        z = blend(height, u**3 * (10 - 15 * u + 6 * u * u)) - height[0]
    if family == "retain":
        vy = 0.55 * np.cos(0.23 * t + rng.uniform(0, 6.28))

    def integrate(v):
        return np.r_[0.0, np.cumsum((v[:-1] + v[1:]) * 0.01)]

    path = np.stack((integrate(vx), integrate(vy), z), axis=1)
    depth = (
        10.0
        if family in ("retain", "stopgo")
        else float(rng.choice([10.0, 15.0, 25.0]))
    )
    drag = rng.uniform(0.145, 0.19) if loaded else rng.uniform(0.075, 0.13)
    mass = rng.uniform(0.94, 1.06) if combo else 1.0
    delay = int(rng.integers(1, 4)) if delayed else 0
    gust = rng.uniform(0.45, 1.0) if delayed else 0.0
    phase = rng.uniform(0.0, 2 * np.pi)
    if family == "retain":
        drag = 0.1
    # Disturbance inputs are simulator-only. Shifts occur mid-flight, without reset.
    final_drag = 0.195 if family == "shifted" else drag
    info = dict(
        family=family,
        slot=slot,
        depth=depth,
        drag=drag,
        final_drag=final_drag,
        mass=mass,
        delay_steps=delay,
        gust=gust,
        phase=phase,
        switches=int(j[-1]),
        target_max=float(np.linalg.norm(np.diff(path, axis=0), axis=1).max() * 50),
    )
    return path.astype("float32"), info
