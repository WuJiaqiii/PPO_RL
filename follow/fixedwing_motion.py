"""Seeded 100 m/s airborne targets for the fixed-wing capture study."""

import numpy as np


SPEED_MPS = 100.0
FAMILIES = ("retain", "surge", "turns", "climb", "mixed", "evasive", "weave", "break", "pop")


def _integrate(v, dt=0.02):
    return np.r_[0.0, np.cumsum((v[:-1] + v[1:]) * 0.5 * dt)]


def draw(family, seed, slot, steps, speed_mps=SPEED_MPS, direction=1.0):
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
    if family == "evasive":
        # Deliberately higher-frequency, larger-amplitude lateral jinking than
        # the scripted "turns"/"mixed" families.  This is still an open-loop
        # evasive maneuver (not a learned adversarial target), matching the
        # next experiment in the review's active-target direction.
        modulation = 1.0 + rng.uniform(0.02, 0.05) * np.sin(
            rng.uniform(0.12, 0.20) * t + rng.uniform(0, 2 * np.pi)
        )
        psi = (
            rng.uniform(0.17, 0.28) * np.sin(
                rng.uniform(0.10, 0.18) * t + rng.uniform(0, 2 * np.pi)
            )
            + rng.uniform(0.05, 0.10) * np.sin(
                rng.uniform(0.26, 0.42) * t + rng.uniform(0, 2 * np.pi)
            )
        )
        z = 0.20 * rng.uniform(10.0, 20.0) * np.sin(
            rng.uniform(0.08, 0.15) * t + rng.uniform(0, 2 * np.pi)
        )
        z = z - z[0]

    if family == "weave":
        # Continuous moderate weaving (a different task style from evasive's
        # high-frequency jinking).
        modulation = 1.0 + rng.uniform(0.02, 0.05) * np.sin(
            rng.uniform(0.08, 0.14) * t + rng.uniform(0, 2 * np.pi)
        )
        psi = rng.uniform(0.20, 0.34) * np.sin(
            rng.uniform(0.07, 0.13) * t + rng.uniform(0, 2 * np.pi)
        )
        z = 0.5 * rng.uniform(10.0, 20.0) * np.sin(
            rng.uniform(0.07, 0.13) * t + rng.uniform(0, 2 * np.pi)
        )
        z = z - z[0]
    if family == "break":
        # A single aggressive break turn plus vertical break, held afterwards.
        t0 = rng.uniform(7.0, 16.0)
        dur = rng.uniform(2.0, 4.0)
        ramp = np.clip((t - t0) / dur, 0.0, 1.0)
        ramp = ramp * ramp * (3.0 - 2.0 * ramp)
        direction = 1.0 if rng.random() > 0.5 else -1.0
        modulation = 1.0 + rng.uniform(0.01, 0.04) * np.sin(
            rng.uniform(0.08, 0.14) * t + rng.uniform(0, 2 * np.pi)
        )
        psi = direction * rng.uniform(0.65, 1.05) * ramp
        z = (1.0 if rng.random() > 0.5 else -1.0) * rng.uniform(35.0, 80.0) * ramp
        z = z - z[0]
    if family == "pop":
        # A vertical pop-up/dive with a smaller lateral component.
        t0 = rng.uniform(7.0, 18.0)
        dur = rng.uniform(1.5, 3.0)
        ramp = np.clip((t - t0) / dur, 0.0, 1.0)
        ramp = ramp * ramp * (3.0 - 2.0 * ramp)
        modulation = 1.0 + rng.uniform(0.01, 0.04) * np.sin(
            rng.uniform(0.08, 0.16) * t + rng.uniform(0, 2 * np.pi)
        )
        psi = rng.uniform(0.08, 0.18) * np.sin(
            rng.uniform(0.08, 0.16) * t + rng.uniform(0, 2 * np.pi)
        )
        z = (1.0 if rng.random() > 0.5 else -1.0) * rng.uniform(40.0, 100.0) * ramp
        z = z - z[0]

    vx = speed * modulation * np.cos(psi)
    vy = speed * modulation * np.sin(psi)
    x = _integrate(vx) * float(direction)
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
