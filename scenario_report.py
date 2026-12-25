#!/usr/bin/env python3
"""Render a performance report from a validate.py validation.json."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="Fixed-wing 25 cm first-entry")
    args = ap.parse_args()
    data = {k: v for k, v in json.loads(Path(args.json).read_text()).items()
            if not k.startswith("_")}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    labels = list(data)
    rates = np.array([data[k]["rate"] * 100 for k in labels])
    lo = np.array([data[k]["ci95"][0] * 100 for k in labels])
    hi = np.array([data[k]["ci95"][1] * 100 for k in labels])
    med = np.array([data[k]["median_capture_s"] or np.nan for k in labels], float)
    fail_parts = ("position", "bounds", "speed", "timeout")
    fail = np.array([[data[k].get("failures", {}).get(p, 0) for p in fail_parts] for k in labels], float)
    fail_frac = fail / np.maximum(fail.sum(axis=1, keepdims=True), 1.0) * 100

    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "n", "captured", "rate_pct", "ci95_lo", "ci95_hi",
                    "median_capture_s", "mean_min_distance", "peak_speed", "peak_tilt", "failures"])
        for k, r in zip(labels, rates):
            d = data[k]
            w.writerow([k, d["n"], d["captured"], round(r, 1), round(d["ci95"][0] * 100, 1),
                        round(d["ci95"][1] * 100, 1), d["median_capture_s"],
                        round(d["mean_min_distance"], 4), round(d["peak_speed"], 2),
                        round(d["peak_tilt"], 2), ";".join(f"{a}:{b}" for a, b in d.get("failures", {}).items())])

    # Sorted capture-rate chart.
    order = np.argsort(rates)
    fig, ax = plt.subplots(figsize=(10, max(5.0, 0.34 * len(labels))))
    y = np.arange(len(labels))
    ax.barh(y, rates[order], xerr=np.vstack([rates[order] - lo[order], hi[order] - rates[order]]),
            color="#3182bd", alpha=0.85, capsize=2)
    ax.set_yticks(y, [labels[i] for i in order], fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Capture rate (%)")
    ax.set_title(args.title + " — capture rate, 95% Wilson CI")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "condition_rates.png", dpi=160)
    plt.close(fig)

    # Median capture time.
    fig, ax = plt.subplots(figsize=(10, max(5.0, 0.34 * len(labels))))
    valid = np.isfinite(med)
    ax.barh(np.arange(valid.sum()), med[valid], color="#31a354", alpha=0.85)
    ax.set_yticks(np.arange(valid.sum()), [labels[i] for i in np.flatnonzero(valid)], fontsize=8)
    ax.set_xlabel("Median first-entry time (s)")
    ax.set_title(args.title + " — median capture time")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "capture_times.png", dpi=160)
    plt.close(fig)

    # Failure-mode composition.
    fig, ax = plt.subplots(figsize=(10, max(5.0, 0.34 * len(labels))))
    left = np.zeros(len(labels))
    colors = {"position": "#fdae6b", "bounds": "#9ecae1", "speed": "#fd8d3c", "timeout": "#bdbdbd"}
    for j, p in enumerate(fail_parts):
        ax.barh(np.arange(len(labels)), fail_frac[:, j], left=left, color=colors[p], label=p)
        left += fail_frac[:, j]
    ax.set_yticks(np.arange(len(labels)), labels, fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of failed episodes (%)")
    ax.set_title(args.title + " — failure-mode composition")
    ax.legend(ncol=4, fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "failure_modes.png", dpi=160)
    plt.close(fig)

    lines = [f"# {args.title}", "",
             f"Source: `{args.json}`", "",
             "| condition | n | captured | rate | 95% CI | median s | mean min dist | failures |",
             "|---|---:|---:|---:|---|---:|---:|---|"]
    for k in labels:
        d = data[k]
        fails = ", ".join(f"{a}:{b}" for a, b in d.get("failures", {}).items()) or "-"
        lines.append(f"| {k} | {d['n']} | {d['captured']} | {d['rate']*100:.1f}% | "
                     f"[{d['ci95'][0]*100:.1f}, {d['ci95'][1]*100:.1f}] | "
                     f"{d['median_capture_s'] if d['median_capture_s'] is not None else '-'} | "
                     f"{d['mean_min_distance']:.3f} | {fails} |")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
