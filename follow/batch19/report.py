"""Selection uses the development split only. A trial includes both start conditions."""

from collections import defaultdict
import csv
from itertools import product
from statistics import mean
import math
import numpy as np
from ..evaluate import write


def families(p, split):
    return p["families"] + (p["unseen"] if split == "heldout" else [])


def collect(directory, p, split):
    expected = set(
        product(
            p["candidates"],
            families(p, split),
            range(p["samples"]),
            ("rest", "matched"),
        )
    )
    data = defaultdict(list)
    for key in p[split]:
        with (directory / f"episodes_{key}.csv").open() as f:
            rows = list(csv.DictReader(f))
        observed = {(r["model"], r["family"], int(r["slot"]), r["start"]) for r in rows}
        if (
            len(rows) != len(expected)
            or observed != expected
            or any(int(r["seed"]) != key for r in rows)
        ):
            raise ValueError(f"unpaired or incomplete cohort {key}")
        for r in rows:
            for k in (
                "complete",
                "success",
                "score",
                "penalized_mae",
                "position_rmse",
                "delta_rms",
                "peak_tilt",
                "max_bad_s",
            ):
                r[k] = float(r[k]) if r[k] != "" else None
                if r[k] is not None and not math.isfinite(r[k]):
                    raise ValueError(f"nonfinite {k}")
            data[r["model"]].append(r)
    return data


def summary(rows):
    def avg(k):
        xs = [r[k] for r in rows if r[k] is not None]
        return mean(xs) if xs else ""

    errors = sorted((r["penalized_mae"] for r in rows), reverse=True)
    return dict(
        episodes=len(rows),
        complete=avg("complete"),
        success=avg("success"),
        score=avg("score"),
        penalized_mae=avg("penalized_mae"),
        worst10_mae=mean(errors[: math.ceil(0.1 * len(errors))]),
        position_rmse=avg("position_rmse"),
        delta_rms=avg("delta_rms"),
        peak_tilt_max=max(r["peak_tilt"] for r in rows),
        max_bad_s=avg("max_bad_s"),
        tilt_failures=sum(r["failure"] == "tilt" for r in rows),
        lost_view=sum(r["failure"] == "visibility" for r in rows),
    )


def rank(r):
    return (
        -r["eligible"],
        -r["worst_success"],
        -r["success"],
        r["worst10_mae"],
        r["penalized_mae"],
        r["model"],
    )


def report(directory, p, split):
    data = collect(directory, p, split)
    table = []
    details = []
    for name, rows in data.items():
        by = {
            f: summary([r for r in rows if r["family"] == f])
            for f in families(p, split)
        }
        details.extend(dict(model=name, family=f, **row) for f, row in by.items())
        overall = summary(rows)
        keep = by["retain"]["success"]
        valid = overall["complete"] >= p["min_complete"] and keep >= p["min_retain"]
        worst = min(by, key=lambda f: by[f]["success"])
        table.append(
            dict(
                model=name,
                eligible=int(valid),
                worst_family=worst,
                worst_success=by[worst]["success"],
                retention=keep,
                **overall,
            )
        )
    if split == "development":
        table.sort(key=rank)
    write(directory / "summary.csv", table)
    write(directory / "families.csv", details)
    return table, data


def paired(directory, p, data, name):
    # Stratified paired bootstrap, sampling whole paths with both initial velocities.
    def trial(r):
        return r["family"], r["seed"], r["slot"], r["start"]

    winner = {trial(r): r for r in data[name]}
    out = []
    for model, rows in data.items():
        if model == name:
            continue
        grouped = defaultdict(lambda: defaultdict(list))
        for r in rows:
            f, key, i, _ = trial(r)
            grouped[f][key, i].append(winner[trial(r)]["success"] - r["success"])
        for label, fs in (
            ("all", families(p, "heldout")),
            ("known", p["families"]),
            ("unseen", p["unseen"]),
        ):
            rng = np.random.default_rng(1921)
            values = []
            samples = []
            for f in fs:
                pairs = list(grouped[f].values())
                values.extend(x for pair in pairs for x in pair)
                block = np.mean(pairs, axis=1)
                samples.append(rng.choice(block, (4000, len(block))).mean(axis=1))
            low, high = np.quantile(np.mean(samples, axis=0), [0.025, 0.975])
            out.append(
                dict(
                    selected=name,
                    reference=model,
                    subset=label,
                    episodes=len(values),
                    wins=values.count(1),
                    losses=values.count(-1),
                    difference=mean(values),
                    low95=low,
                    high95=high,
                )
            )
    if out:
        write(directory / "paired.csv", out)
