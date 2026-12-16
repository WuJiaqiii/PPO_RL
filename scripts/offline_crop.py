"""Offline reframing of synthetic 2D footage. No simulator or actuator dependencies."""

import numpy as np


def clips(case, seed, n, frames):
    rng = np.random.default_rng(seed)
    t = np.arange(frames)[:, None] / 25
    phase = rng.uniform(-np.pi, np.pi, (1, n))
    f = rng.uniform(0.45, 1.15, (1, n))
    a = phase + f * t
    x = np.zeros((frames, n))
    y = x.copy()
    if case == 1:
        x += rng.uniform(-0.23, 0.23, (1, n))
        y += rng.uniform(-0.23, 0.23, (1, n))
    if case in (2, 3):
        u = np.linspace(-1, 1, frames)[:, None]
        x += 0.32 * (u if case == 2 else u**3) * np.sign(phase)
        y += 0.16 * np.sin(phase)
    if case >= 4:
        x += 0.32 * np.sin(a)
        y += 0.25 * np.sin(2 * a + 0.5)
    w = np.full_like(x, 0.095)
    h = np.full_like(x, 0.12)
    if case >= 5:
        size = 1 + 0.42 * np.cos(0.8 * a)
        w *= size
        h *= size
    if case >= 6:
        w *= 1 + 0.28 * np.sin(3 * a)
        h *= 1 + 0.18 * np.cos(2 * a)
    if case == 7:
        scale = rng.uniform(0.65, 1.08, (1, n))
        x *= scale
        y *= scale
        w *= scale
        h *= scale
    return np.stack((x + 0.5, y + 0.5, w, h), axis=-1)


def smooth(x, weight):
    # Offline tridiagonal solve for sum |crop - center|² + weight * sum |delta crop|²
    if len(x) < 2:
        return x.copy()
    b = x.copy()
    diag = np.full(len(x), 1.0 + 2 * weight)
    diag[[0, -1]] -= weight
    for i in range(1, len(x)):
        factor = weight / diag[i - 1]
        diag[i] -= factor * weight
        b[i] += factor * b[i - 1]
    b[-1] /= diag[-1]
    for i in range(len(x) - 2, -1, -1):
        b[i] = (b[i] + weight * b[i + 1]) / diag[i]
    return b


def benchmark(box, weight=16.0):
    center = box[..., :2]
    half = 0.23
    rows = []
    trace = [box[:, 0]]
    for name, path in [
        ("fixed", np.full_like(center, 0.5)),
        ("direct", center),
        ("offline", smooth(center, weight)),
    ]:
        crop = path.clip(half, 1 - half)
        delta = center - crop
        visible = (np.abs(delta) + box[..., 2:] / 2 <= half + 1e-10).all(-1)
        error = np.linalg.norm(delta, axis=-1) / (2 * half)
        jitter = np.linalg.norm(np.diff(crop, n=2, axis=0), axis=-1) / (2 * half)
        rows.append(
            dict(
                method=name,
                visible=float(visible.mean()),
                whole_clip=float(visible.all(0).mean()),
                center_rms=float(np.sqrt(np.mean(error**2))),
                p95_center=float(np.quantile(error, 0.95)),
                jitter=float(jitter.mean()),
            )
        )
        trace.append(crop[:, 0])
    return rows, np.concatenate(trace, axis=-1)
