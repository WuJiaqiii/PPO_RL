"""Seeded 100 m/s airborne targets for the fixed-wing capture study."""

import numpy as np


SPEED_MPS = 100.0
FAMILIES = ("retain", "surge", "turns", "climb", "mixed")


def _integrate(v, dt=0.02):
    return np.r_[0.0, np.cumsum((v[:-1] + v[1:]) * 0.5 * dt)]


def draw(family, seed, slot, steps, speed_mps=SPEED_MPS):
    if family not in FAMILIES:
        raise ValueError(f"unknown fixed-wing target family: {family}")
    rng = np.random.default_rng([seed, FAMILIES.index(family), slot])
    t = np.arange(steps + 1) / 50.0
    speed = np.full_like(t, float(speed_mps))
    modulation = np.ones_like(t)
    psi = np.zeros_like(t)
    z = np.zeros_like(t)

    if family in ("surge", "mixed"):
        modulation = 1.0 + rng.uniform(0.02, 0.06) * np.sin(
            rng.uniform(0.10, 0.16) * t + rng.uniform(0, 2 * np.pi)
        )
    if family in ("turns", "mixed"):
        psi = rng.uniform(0.15, 0.35) * np.sin(
            rng.uniform(0.05, 0.10) * t + rng.uniform(0, 2 * np.pi)
        )
    if family in ("climb", "mixed"):
        z = rng.uniform(10.0, 30.0) * np.sin(
            rng.uniform(0.06, 0.10) * t + rng.uniform(0, 2 * np.pi)
        )
        z = z - z[0]

    vx = speed * modulation * np.cos(psi)
    vy = speed * modulation * np.sin(psi)
    x = _integrate(vx)
    y = _integrate(vy)
    info = dict(
        family=family,
        slot=slot,
        depth=25.0,
        drag=0.1,
        final_drag=0.1,
        mass=1.0,
        delay_steps=0,
        gust=0.0,
        phase=0.0,
        switches=0,
        target_max=float(np.linalg.norm(np.diff(np.stack((x, y, z), 1), axis=0), axis=1).max() * 50),
        target_speed_mps=float(speed_mps),
    )
    return np.stack((x, y, z), axis=1).astype("float32"), info
