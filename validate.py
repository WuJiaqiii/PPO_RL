#!/usr/bin/env python3
"""Validate the B43 head-on and B44 reacquisition scenarios.

Examples:
  python validate.py --config configs/capture_fixedwing_b37_headon.yaml \
      --suite headon --seeds 429101 429102
  python validate.py --config configs/capture_fixedwing_b37_headon_reacquire.yaml \
      --suite b44_headon --seeds 429101 429102
"""
from argparse import ArgumentParser
from copy import deepcopy
import csv
import json
import math
from pathlib import Path
import statistics

from follow.config import settings
from follow.capture import evaluate_capture


CONDITIONS = {
    "nominal": {},
    "evasive": {"campaign": {"families": ["evasive"]}},
    "weave": {"campaign": {"families": ["weave"]}},
    "break": {"campaign": {"families": ["break"]}},
    "delay2": {"disturbance": {"actuator_delay_steps": 2}},
    "noise1": {"center_sigma_px": 1.0},
    "init120": {"campaign": {"initial_speed_mps": 120.0}},
    "evasive_hard": {
        "campaign": {"families": ["evasive"], "initial_speed_mps": 120.0,
                     "target_speed_mps": 110.0},
        "center_sigma_px": 1.0, "wind_mps": 10.0,
        "disturbance": {"actuator_delay_steps": 1, "gust_amp": 0.8, "wind_phase_deg": 0.0},
    },
    "evasive_degraded": {
        "campaign": {"families": ["evasive"]},
        "center_sigma_px": 1.0,
        "disturbance": {"actuator_delay_steps": 1},
        "world": {"camera": {
            "gimbal_servo_rate_deg_s": 90.0,
            "gimbal_servo_accel_deg_s2": 300.0,
            "gimbal_servo_gain": 6.0,
        }},
    },
}

# Head-on (opposite target direction) validation. The target is physically
# larger (2 m apparent size) so it remains visible at 0.5--1.5 km; the score is
# still the same 25 cm geometric first-entry sphere.
CONDITIONS.update({
    "headon_r500": {"long_range": {"native": [], "ideal": [500]}},
    "headon_r750": {"long_range": {"native": [], "ideal": [750]}},
    "headon_r1000": {"long_range": {"native": [], "ideal": [1000]}},
    "headon_r1250": {"long_range": {"native": [], "ideal": [1250]}},
    "headon_r1500": {"long_range": {"native": [], "ideal": [1500]}},
    "headon_t80": {"long_range": {"native": [], "ideal": [1000]}, "campaign": {"target_speed_mps": 80.0}},
    "headon_t110": {"long_range": {"native": [], "ideal": [1000]}, "campaign": {"target_speed_mps": 110.0}},
    "headon_t120": {"long_range": {"native": [], "ideal": [1000]}, "campaign": {"target_speed_mps": 120.0}},
    "headon_i80": {"long_range": {"native": [], "ideal": [1000]}, "campaign": {"initial_speed_mps": 80.0}},
    "headon_i125": {"long_range": {"native": [], "ideal": [1000]}, "campaign": {"initial_speed_mps": 125.0}},
    "headon_weave": {"long_range": {"native": [], "ideal": [1500]}, "campaign": {"families": ["weave"]}},
    "headon_break": {"long_range": {"native": [], "ideal": [1500]}, "campaign": {"families": ["break"]}},
    "headon_evasive": {"long_range": {"native": [], "ideal": [1500]}, "campaign": {"families": ["evasive"]}},
    "headon_delay1": {"long_range": {"native": [], "ideal": [1000]}, "disturbance": {"actuator_delay_steps": 1}},
    "headon_noise1": {"long_range": {"native": [], "ideal": [1000]}, "center_sigma_px": 1.0},
})

SUITES = {
    "headon": [
        "headon_r500", "headon_r750", "headon_r1000", "headon_r1250", "headon_r1500",
        "headon_t80", "headon_t110", "headon_t120", "headon_i80", "headon_i125",
        "headon_weave", "headon_break", "headon_evasive", "headon_delay1", "headon_noise1",
    ],
    "b44_reacquire": [
        "nominal", "evasive", "evasive_hard", "evasive_degraded",
        "weave", "break", "delay2", "noise1", "init120",
    ],
    "b44_headon": [
        "headon_r1000", "headon_r1500", "headon_weave",
        "headon_evasive", "headon_delay1", "headon_noise1",
    ],
}


def deep_update(dst, src):
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            deep_update(dst[key], value)
        else:
            dst[key] = deepcopy(value)
    return dst


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def apply_condition(c, extra):
    c = deepcopy(c)
    deep_update(c, deepcopy(extra))
    return c


def aggregate(rows):
    n = len(rows)
    k = sum(bool(r["captured"]) for r in rows)
    p, lo, hi = wilson(k, n)
    times = [float(r["capture_s"]) for r in rows if r["captured"] and r["capture_s"] != ""]
    fails = {}
    for r in rows:
        if not r["captured"]:
            fails[r["failure"]] = fails.get(r["failure"], 0) + 1
    return {
        "n": n,
        "captured": k,
        "rate": p,
        "ci95": [lo, hi],
        "median_capture_s": statistics.median(times) if times else None,
        "mean_min_distance": statistics.mean(float(r["min_distance"]) for r in rows) if n else None,
        "peak_speed": max(float(r["peak_speed"]) for r in rows) if n else None,
        "peak_tilt": max(float(r["peak_tilt"]) for r in rows) if n else None,
        "failures": fails,
        "reacquire_loss_events_mean": (
            statistics.mean(float(r.get("reacquire_loss_events", 0)) for r in rows)
            if n else None
        ),
        "reacquire_reacq_events_mean": (
            statistics.mean(float(r.get("reacquire_reacq_events", 0)) for r in rows)
            if n else None
        ),
    }


def main():
    ap = ArgumentParser()
    ap.add_argument("--config", default="configs/capture_fixedwing_b37_headon_reacquire.yaml")
    ap.add_argument("--suite", default="b44_headon", choices=sorted(SUITES))
    ap.add_argument("--seeds", nargs="+", type=int, default=[429101, 429102, 429103, 429104, 429105])
    ap.add_argument("--out", default="runs/b44_headon")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = settings(args.config)
    base["backend"] = "airlib"
    base.setdefault("wind_mps", 0.0)

    results = {}
    flat = []
    family = {}
    for name in SUITES[args.suite]:
        c = apply_condition(base, CONDITIONS[name])
        rows = []
        for seed in args.seeds:
            rows.extend(evaluate_capture(c, seed, "cpu"))
        summary = aggregate(rows)
        results[name] = summary
        for r in rows:
            row = dict(r)
            row["condition"] = name
            flat.append(row)
            fam = family.setdefault(name, {})
            fam.setdefault(r["family"], []).append(r)
        print(f"{name:12s} {summary['captured']:3d}/{summary['n']:<3d} "
              f"{summary['rate']*100:5.1f}%  median={summary['median_capture_s']}")
    all_rows = [r for rows in family.values() for famrows in rows.values() for r in famrows]
    results["_combined"] = aggregate(all_rows)

    with open(out / "validation_rows.csv", "w", newline="") as f:
        if flat:
            w = csv.DictWriter(f, fieldnames=list(flat[0].keys()))
            w.writeheader()
            w.writerows(flat)
    with open(out / "validation.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    with open(out / "validation.md", "w") as f:
        f.write("# Fixed-wing capture validation\n\n")
        f.write(f"config: `{args.config}`  \n")
        f.write(f"suite: `{args.suite}`  \nseeds: `{args.seeds}`\n\n")
        f.write("| condition | captured | rate | 95% CI | median s | failures |\n")
        f.write("|---|---:|---:|---|---:|---|\n")
        for name, s in results.items():
            if name.startswith("_"):
                continue
            ci = f"{s['ci95'][0]*100:.1f}–{s['ci95'][1]*100:.1f}%"
            med = "" if s["median_capture_s"] is None else f"{s['median_capture_s']:.2f}"
            f.write(
                f"| {name} | {s['captured']}/{s['n']} | {s['rate']*100:.1f}% | {ci} | {med} | {s['failures']} |\n"
            )
        c = results["_combined"]
        f.write(
            f"\n**Combined:** {c['captured']}/{c['n']} = {c['rate']*100:.1f}% "
            f"(95% CI {c['ci95'][0]*100:.1f}–{c['ci95'][1]*100:.1f}%)\n"
        )
    print(f"combined {results['_combined']['captured']}/{results['_combined']['n']} "
          f"= {results['_combined']['rate']*100:.1f}%")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
