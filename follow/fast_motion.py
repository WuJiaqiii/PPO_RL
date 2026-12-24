"""Seeded 50 m/s target paths for the high-speed capture benchmark.

The target is a prescribed point-mass reference, not an AirLib rotorcraft.  Each
family starts from rest and accelerates smoothly to a 50 m/s cruise, so the
same paths can be used with both rest and matched follower launches.  Lateral
and vertical accelerations are kept small enough for a high-speed quad with a
roughly 3.5 T/W envelope.
"""

import numpy as np


SPEED_MPS = 50.0
SPEED_TAU_S = 5.0
FAMILIES = ("retain", "surge", "turns", "climb", "mixed")


def _integrate(v, dt=0.02):
    return np.r_[0.0, np.cumsum((v[:-1] + v[1:]) * 0.5 * dt)]


def draw(family, seed, slot, steps):
    if family not in FAMILIES:
        raise ValueError(f"unknown high-speed target family: {family}")
    rng = np.random.default_rng([seed, FAMILIES.index(family), slot])
    t = np.arange(steps + 1) / 50.0
    speed = SPEED_MPS * (1.0 - np.exp(-t / SPEED_TAU_S))
    modulation = np.ones_like(t)
    psi = np.zeros_like(t)
    z = np.zeros_like(t)

    if family in ("surge", "mixed"):
        amplitude = rng.uniform(0.03, 0.07)
        omega = rng.uniform(0.12, 0.18)
        modulation = 1.0 + amplitude * np.sin(omega * t + rng.uniform(0, 2 * np.pi))

    if family in ("turns", "mixed"):
        amplitude = rng.uniform(0.25, 0.65)
        omega = rng.uniform(0.08, 0.16)
        psi = amplitude * np.sin(omega * t + rng.uniform(0, 2 * np.pi))

    if family in ("climb", "mixed"):
        amplitude = rng.uniform(15.0, 35.0)
        omega = rng.uniform(0.12, 0.16)
        z = amplitude * np.sin(omega * t + rng.uniform(0, 2 * np.pi))
        z = z - z[0]

    vx = speed * modulation * np.cos(psi)
    vy = speed * modulation * np.sin(psi)
    x = _integrate(vx)
    y = _integrate(vy)

    depth = 25.0
    drag = 0.1
    info = dict(
        family=family,
        slot=slot,
        depth=depth,
        drag=drag,
        final_drag=drag,
        mass=1.0,
        delay_steps=0,
        gust=0.0,
        phase=0.0,
        switches=0,
        target_max=float(np.linalg.norm(np.diff(np.stack((x, y, z), 1), axis=0), axis=1).max() * 50),
        target_speed_mps=SPEED_MPS,
    )
    return np.stack((x, y, z), axis=1).astype("float32"), info
