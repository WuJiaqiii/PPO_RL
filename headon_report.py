#!/usr/bin/env python3
"""Create B43 head-on charts and report from a validate.py JSON."""
from argparse import ArgumentParser
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def main():
    ap = ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="B43 head-on 25 cm first-entry")
    args = ap.parse_args()
    all_data = json.loads(Path(args.json).read_text())
    data = {k: v for k, v in all_data.items() if not k.startswith("_")}
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    labels = list(data)
    rates = np.array([data[k]["rate"] * 100 for k in labels])
    lo = np.array([data[k]["ci95"][0] * 100 for k in labels])
    hi = np.array([data[k]["ci95"][1] * 100 for k in labels])

    # Summary CSV
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "n", "captured", "rate_pct", "ci95_lo", "ci95_hi",
                    "median_capture_s", "mean_min_distance", "peak_speed", "peak_tilt", "failures"])
        for k in labels:
            d = data[k]
            w.writerow([k, d["n"], d["captured"], round(d["rate"]*100, 1),
                        round(d["ci95"][0]*100, 1), round(d["ci95"][1]*100, 1),
                        d["median_capture_s"], round(d["mean_min_distance"], 4),
                        round(d["peak_speed"], 2), round(d["peak_tilt"], 2),
                        ";".join(f"{a}:{b}" for a, b in d.get("failures", {}).items())])

    # All condition rates
    order = np.argsort(rates)
    fig, ax = plt.subplots(figsize=(10, 7.2))
    y = np.arange(len(labels))
    ax.barh(y, rates[order], xerr=np.vstack([rates[order]-lo[order], hi[order]-rates[order]]),
            color="#2458A6", alpha=.88, capsize=2)
    ax.set_yticks(y, [labels[i] for i in order], fontsize=8)
    ax.set_xlim(0, 100); ax.set_xlabel("Capture rate (%)")
    ax.set_title(args.title + " — condition capture rates, 95% Wilson CI", loc="left", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=.25)
    fig.tight_layout(); fig.savefig(out / "condition_rates.png", dpi=200, facecolor="white"); plt.close(fig)

    def line_plot(name, xs, conds, xlabel, title, color="#2458A6"):
        ys=[]; lows=[]; highs=[]
        for c in conds:
            d=data[c]; ys.append(d["rate"]*100); lows.append(d["ci95"][0]*100); highs.append(d["ci95"][1]*100)
        fig, ax = plt.subplots(figsize=(7.0, 3.8))
        ax.plot(xs, ys, marker="o", color=color, lw=2, ms=6)
        ax.fill_between(xs, lows, highs, color=color, alpha=.15)
        for x, yv in zip(xs, ys):
            ax.annotate(f"{yv:.1f}", (x, yv), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color="#374B5E")
        ax.set_xlim(min(xs)-.05*max(xs), max(xs)+.05*max(xs)); ax.set_ylim(0, 100)
        ax.set_xlabel(xlabel); ax.set_ylabel("Capture rate (%)")
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
        ax.grid(axis="y", alpha=.25); ax.set_axisbelow(True)
        fig.tight_layout(); fig.savefig(out / name, dpi=200, facecolor="white"); plt.close(fig)

    line_plot("range_sweep.png", [500,750,1000,1250,1500],
              ["headon_r500","headon_r750","headon_r1000","headon_r1250","headon_r1500"],
              "Initial range (m)", "Head-on: capture rate vs initial range")
    line_plot("target_speed_sweep.png", [80,100,110,120],
              ["headon_t80","headon_r1000","headon_t110","headon_t120"],
              "Target speed (m/s)", "Head-on: capture rate vs target speed")
    line_plot("init_speed_sweep.png", [80,100,125],
              ["headon_i80","headon_r1000","headon_i125"],
              "Pursuer initial speed (m/s)", "Head-on: capture rate vs initial speed", color="#09858C")
    # Retain vs maneuver at 1500 m
    fams=["headon_r1500","headon_weave","headon_break","headon_evasive"]
    fig, ax=plt.subplots(figsize=(7.0,3.8))
    vals=[data[c]["rate"]*100 for c in fams]
    colors=["#2458A6","#09858C","#D65A5A","#E0A458"]
    ax.bar(range(len(fams)), vals, color=colors, width=.62)
    for i,v in enumerate(vals): ax.text(i, v+1.2, f"{v:.1f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(fams)), ["retain","weave","break","evasive"])
    ax.set_ylim(0,100); ax.set_ylabel("Capture rate (%)")
    ax.set_title("Head-on: target-family comparison at 1500 m", loc="left", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=.25); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig(out/"family_compare.png", dpi=200, facecolor="white"); plt.close(fig)

    # Failure modes
    fail_parts=("position","bounds","speed","timeout")
    fail=np.array([[data[k].get("failures",{}).get(p,0) for p in fail_parts] for k in labels],float)
    fail_frac=fail/np.maximum(fail.sum(axis=1,keepdims=True),1)*100
    fig, ax=plt.subplots(figsize=(10, max(5,0.34*len(labels))))
    left=np.zeros(len(labels)); colors={"position":"#fdae6b","bounds":"#9ecae1","speed":"#fd8d3c","timeout":"#bdbdbd"}
    for j,p in enumerate(fail_parts):
        ax.barh(np.arange(len(labels)), fail_frac[:,j], left=left, color=colors[p], label=p)
        left += fail_frac[:,j]
    ax.set_yticks(np.arange(len(labels)), labels, fontsize=8)
    ax.set_xlim(0,100); ax.set_xlabel("Share of failed episodes (%)")
    ax.set_title(args.title + " — failure modes", loc="left", fontsize=12, fontweight="bold")
    ax.legend(ncol=4, fontsize=8, loc="lower right"); ax.grid(axis="x", alpha=.25)
    fig.tight_layout(); fig.savefig(out/"failure_modes.png", dpi=200, facecolor="white"); plt.close(fig)

    # Markdown report table
    lines=[f"# {args.title}", "", "Source: `headon_validation.json`", "",
           "| condition | n | captured | rate | 95% CI | median s | failures |",
           "|---|---:|---:|---:|---|---:|---|"]
    for k in labels:
        d=data[k]; fail=", ".join(f"{a}:{b}" for a,b in d.get("failures",{}).items()) or "-"
        lines.append(f"| {k} | {d['n']} | {d['captured']} | {d['rate']*100:.1f}% | "
                     f"[{d['ci95'][0]*100:.1f}, {d['ci95'][1]*100:.1f}] | "
                     f"{d['median_capture_s'] if d['median_capture_s'] is not None else '-'} | {fail} |")
    (out/"headon_report_table.md").write_text("\n".join(lines)+"\n")
    print("wrote", out)

if __name__ == "__main__":
    main()
