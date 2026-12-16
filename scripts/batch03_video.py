"""Offline postproduction only. Project animated cuboids into a fixed synthetic film frame."""

from itertools import product
import numpy as np
from scripts.offline_crop import smooth
from scripts.run_batch02 import table


def project(points, fov):
    if not 0 < fov < 180 or np.any(points[..., 2] <= 0):
        raise ValueError("Invalid perspective")
    scale = 0.5 / np.tan(np.deg2rad(fov) / 2)
    uv = 0.5 + points[..., :2] / points[..., 2:] * [scale, scale * 16 / 9]
    lo, hi = uv.min(-2), uv.max(-2)
    return np.concatenate(((lo + hi) / 2, hi - lo), -1)


def footage(case, seed, n, ticks):
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 2 * np.pi, (1, n))
    t = np.arange(ticks)[:, None] / 25
    a = t * rng.uniform(0.65, 1.3, (1, n)) + phase
    center = np.stack(
        (1.85 * np.sin(a), 0.82 * np.cos(2 * a), 5 + 0.95 * np.cos(a)), axis=-1
    )
    if case == 0:
        center[:] = [0, 0, 5]
    if case == 3:
        center[..., 0] *= 1.55
    corners = np.array(list(product([-1.0, 1.0], repeat=3))) * [0.43, 0.32, 0.23]
    x, y, z = corners.T
    ang = 1.4 * a[..., None] if case >= 2 else np.zeros_like(a[..., None])
    offsets = np.stack(
        (
            x * np.cos(ang) + z * np.sin(ang),
            y + 0 * ang,
            z * np.cos(ang) - x * np.sin(ang),
        ),
        axis=-1,
    )
    return project(center[:, :, None, :] + offsets, 55 if case == 3 else 75)


def features(x):
    # Explicit future context. This model processes complete clips, not a live stream.
    return np.stack(
        [
            x[np.clip(np.arange(len(x)) + k, 0, len(x) - 1)]
            for k in (-8, -4, -2, -1, 0, 1, 2, 4, 8)
        ],
        axis=-1,
    )


def fit_editor(n, ticks):
    # Distill the offline smoothing reference on separate clips.
    x = footage(2, 65000, n, ticks)[..., :2] - 0.5
    a = features(x).reshape(-1, 9)
    b = smooth(x, 16.0).ravel()
    return np.linalg.solve(a.T @ a + 0.001 * np.eye(9), a.T @ b)


def video_suite(root, smoke, progress):
    n, ticks = (4, 25) if smoke else (128, 300)
    weights = fit_editor(n, ticks)
    np.savetxt(root / "editor_weights.csv", weights)
    rows = []
    for case in range(4):
        for seed in ([66001] if smoke else [66001, 66002, 66003]):
            boxes = footage(case, seed, n, ticks)
            center = boxes[..., :2]
            half = boxes[..., 2:] / 2
            inside = (np.abs(center - 0.5) + half <= 0.5 + 1e-10).all(-1)
            trace = [boxes[:, 0]]
            for name, path in [
                ("fixed", np.full_like(center, 0.5)),
                ("direct", center),
                ("offline", smooth(center, 16.0)),
                ("learned_offline", 0.5 + features(center - 0.5) @ weights),
            ]:
                crop = np.clip(path, 0.23, 0.77)
                delta = center - crop
                visible = (np.abs(delta) + half <= 0.23 + 1e-10).all(-1)
                err = np.linalg.norm(delta, axis=-1) / 0.46
                rows.append(
                    dict(
                        case=case,
                        seed=seed,
                        method=name,
                        source_visible=inside.mean(),
                        visible=visible.mean(),
                        visible_given_source=(
                            visible[inside].mean() if inside.any() else ""
                        ),
                        full_clip=visible.all(0).mean(),
                        center_rms=np.sqrt(np.mean(err**2)),
                        jitter=np.linalg.norm(
                            np.diff(crop, n=2, axis=0), axis=-1
                        ).mean()
                        / 0.46,
                    )
                )
                trace.append(crop[:, 0])
            np.savetxt(
                root / f"V{case}_{seed}.csv",
                np.concatenate(trace, axis=1),
                delimiter=",",
                header="cx,cy,w,h,fixed_x,fixed_y,direct_x,direct_y,offline_x,offline_y,learned_x,learned_y",
                comments="",
            )
        progress(1, f"V{case}")
    table(root / "video.csv", rows)
