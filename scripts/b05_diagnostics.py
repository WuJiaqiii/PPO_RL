"""Window sensitivity and paired failure analysis for static hold."""

from itertools import combinations
import numpy as np
from scripts.b04_precision import evaluate, baselines, restore
from scripts.batch03_metrics import write_csv


def windows(y):
    h, n, _ = y.shape
    bad = y[:, :, :3] >= np.array([0.1, 0.1, 0.087], dtype=y.dtype)
    live = y[-1, :, 3] == 0
    for size in sorted({k for k in [1, 10, 25, 50, 100, 250, h] if k <= h}):
        violations = bad[-size:].any(0)
        good = ~violations.any(1) & live
        code = violations @ np.array([1, 2, 4])
        code[~live] = 8
        counts = np.bincount(code, minlength=9)
        yield dict(
            frames=size,
            seconds=size / 50,
            n=n,
            stable=good.mean(),
            pos_pass=(~violations[:, 0] & live).mean(),
            speed_pass=(~violations[:, 1] & live).mean(),
            attitude_pass=(~violations[:, 2] & live).mean(),
            **dict(
                zip(
                    ["stable_n", "p", "v", "pv", "r", "pr", "vr", "pvr", "boundary"],
                    counts,
                )
            ),
        ), code


def load_panel(root, d):
    models = baselines(root, d)
    for i in range(6):
        for seed in [201, 202, 203]:
            model, _ = restore(
                root / "b04" / f"P{0 if i==5 else i}_{seed}" / f"P{i}.pt",
                models["feedback71"],
                d,
            )
            models[f"P{i}_{seed}"] = model
    return models


def audit(root, weights, device, short, progress):
    models = load_panel(weights, device)
    n, h = (8, 50) if short else (128, 500)
    summary = []
    sensitivity = []
    overlap = []
    raw = []
    outcomes = []
    for case in [3, 0, 1, 2, 9]:
        for seed in ([96001] if short else [96001, 96002, 96003]):
            codes = {}

            def record(name, y):
                for row, code in windows(y):
                    line = dict(case=case, seed=seed, method=name, **row)
                    sensitivity.append(line)
                    if row["frames"] == 50:
                        summary.append(line)
                        codes[name] = code
                        outcomes.extend(
                            dict(case=case, seed=seed, method=name, slot=j, code=c)
                            for j, c in enumerate(code)
                        )

            result = evaluate(models, case, seed, n, h, device, observer=record)
            for r in result:
                if not np.isclose(r["stable"], (codes[r["method"]] == 0).mean()):
                    raise ValueError("Inconsistent window")
            raw.extend(result)
            for a, b in combinations(codes, 2):
                x, y = codes[a] != 0, codes[b] != 0
                overlap.append(
                    dict(
                        case=case,
                        seed=seed,
                        left=a,
                        right=b,
                        both=(x & y).sum(),
                        left_only=(x & ~y).sum(),
                        right_only=(~x & y).sum(),
                        neither=(~x & ~y).sum(),
                        delta_stable=(x.astype(float) - y).mean(),
                    )
                )
            progress(f"A R{case:02} seed={seed}")
    for key, rows in [
        ("window_sensitivity", sensitivity),
        ("stability_breakdown", summary),
        ("failure_overlap", overlap),
        ("episode_codes", outcomes),
        ("audit_metrics", raw),
    ]:
        write_csv(root / (key + ".csv"), rows)
