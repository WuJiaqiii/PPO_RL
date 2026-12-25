#!/usr/bin/env python3
"""Run a named validation suite with Wilson confidence intervals.

Examples:
  python validate.py --suite nominal --seeds 429101 429102 429103 429104 429105
  python validate.py --suite rich --seeds 429101 429102 429103 429104 429105
  python validate.py --suite hard --seeds 429101
"""
from argparse import ArgumentParser
from copy import deepcopy
import csv
import json
import math
from pathlib import Path
import statistics

import batch30
from follow.config import settings
from follow.capture import evaluate_capture


CONDITIONS = {
    "nominal": {},
    "target110": {"campaign": {"target_speed_mps": 110.0}},
    "init80": {"campaign": {"initial_speed_mps": 80.0}},
    "init120": {"campaign": {"initial_speed_mps": 120.0}},
    "init125": {"campaign": {"initial_speed_mps": 125.0}},
    "routine": {"campaign": {"families": ["retain", "surge", "climb"]}},
    "complex": {"campaign": {"families": ["turns", "mixed"]}},
    "complex_hard": {
        "campaign": {"families": ["turns", "mixed"], "initial_speed_mps": 120.0,
                     "target_speed_mps": 110.0},
        "center_sigma_px": 1.0, "wind_mps": 10.0,
        "disturbance": {"actuator_delay_steps": 1, "gust_amp": 0.8, "wind_phase_deg": 0.0},
    },
    "evasive": {"campaign": {"families": ["evasive"]}},
    "weave": {"campaign": {"families": ["weave"]}},
    "break": {"campaign": {"families": ["break"]}},
    "pop": {"campaign": {"families": ["pop"]}},
    "weave_hard": {
        "campaign": {"families": ["weave"], "initial_speed_mps": 120.0,
                     "target_speed_mps": 110.0},
        "center_sigma_px": 1.0, "wind_mps": 10.0,
        "disturbance": {"actuator_delay_steps": 1, "gust_amp": 0.8, "wind_phase_deg": 0.0},
    },
    "break_hard": {
        "campaign": {"families": ["break"], "initial_speed_mps": 120.0,
                     "target_speed_mps": 110.0},
        "center_sigma_px": 1.0, "wind_mps": 10.0,
        "disturbance": {"actuator_delay_steps": 1, "gust_amp": 0.8, "wind_phase_deg": 0.0},
    },
    "pop_hard": {
        "campaign": {"families": ["pop"], "initial_speed_mps": 120.0,
                     "target_speed_mps": 110.0},
        "center_sigma_px": 1.0, "wind_mps": 10.0,
        "disturbance": {"actuator_delay_steps": 1, "gust_amp": 0.8, "wind_phase_deg": 0.0},
    },
    "init60": {"campaign": {"initial_speed_mps": 60.0}},
    "target80": {"campaign": {"target_speed_mps": 80.0}},
    "target120": {"campaign": {"target_speed_mps": 120.0}},
    "delay3": {"disturbance": {"actuator_delay_steps": 3}},
    "noise2": {"center_sigma_px": 2.0},
    "wind20": {"wind_mps": 20.0},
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
    "mixed_combo": {
        "campaign": {"initial_speed_mps": 120.0},
        "center_sigma_px": 1.0,
        "disturbance": {"actuator_delay_steps": 1},
    },
    "mixed_hard": {
        "campaign": {"initial_speed_mps": 120.0, "target_speed_mps": 110.0},
        "center_sigma_px": 1.0, "wind_mps": 10.0,
        "disturbance": {"actuator_delay_steps": 2, "gust_amp": 0.8, "wind_phase_deg": 0.0},
    },
    "mixed_high": {
        "campaign": {"initial_speed_mps": 125.0},
        "center_sigma_px": 1.0,
        "disturbance": {"actuator_delay_steps": 1, "gust_amp": 0.8},
    },
    "roll20": {"campaign": {"initial_attitude_deg": [20.0, 0.0, 0.0]}},
    "pitch20": {"campaign": {"initial_attitude_deg": [0.0, 20.0, 0.0]}},
    "offset2": {"campaign": {"initial_offset_scale": 2.0}},
    "wind10": {"wind_mps": 10.0},
    "target90": {"campaign": {"target_speed_mps": 90.0}},
    "yaw30": {"campaign": {"initial_attitude_deg": [0.0, 0.0, 30.0]}},
    "yaw60": {"campaign": {"initial_attitude_deg": [0.0, 0.0, 60.0]}},
    "delay1": {"disturbance": {"actuator_delay_steps": 1}},
    "delay2": {"disturbance": {"actuator_delay_steps": 2}},
    "gust": {"wind_mps": 10.0, "disturbance": {"gust_amp": 0.8}},
    "noise1": {"center_sigma_px": 1.0},
    "gimbal_low": {"world": {"camera": {
        "gimbal_servo_rate_deg_s": 90.0,
        "gimbal_servo_accel_deg_s2": 300.0,
        "gimbal_servo_gain": 6.0,
    }}},
    "visible25": {"capture": {"require_visible": True}},
    "full_gimbal": {"world": {"camera": {
        "gimbal_pan_deg": 180.0,
        "gimbal_tilt_deg": 90.0,
    }}},
    "shadow": {"diagnostics": {"shadow": True}},
}

SUITES = {
    "nominal": ["nominal"],
    "rich": ["nominal", "target110", "init80", "init120", "roll20", "pitch20", "offset2", "wind10"],
    "hard": ["target90", "yaw30", "yaw60"],
    "stability": ["nominal", "delay1", "delay2", "gust", "noise1", "gimbal_low", "init120", "target110"],
    "visibility": ["visible25"],
    "delay": ["delay1", "delay2"],
    "reacquire": ["nominal"],
    "maneuver": ["routine", "complex"],
    "complexity": ["routine", "complex", "complex_hard"],
    "speed": ["nominal", "init80", "init120", "init125"],
    "mixed": ["nominal", "delay1", "delay2", "noise1", "init80", "init120", "init125",
              "mixed_combo", "mixed_hard", "mixed_high"],
    "mixed_complex": ["complex", "complex_hard"],
    "evasive": ["evasive", "evasive_hard", "evasive_degraded"],
    "evasive_clean": ["evasive"],
    "b42_core": ["nominal", "routine", "complex", "evasive", "weave", "break", "pop",
                 "init60", "init80", "init120", "init125",
                 "target80", "target110", "target120",
                 "delay1", "delay2", "delay3", "noise1", "noise2", "gimbal_low"],
    "b42_stress": ["wind10", "wind20", "gust", "roll20", "pitch20", "yaw30", "offset2",
                   "mixed_combo", "mixed_hard", "mixed_high", "complex_hard",
                   "evasive_degraded", "evasive_hard", "weave_hard", "break_hard", "pop_hard"],
    "state_ref": ["full_gimbal", "shadow"],
    "all": list(CONDITIONS),
}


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
    batch30.deep_update(c, deepcopy(extra))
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
    }


def main():
    ap = ArgumentParser()
    ap.add_argument("--config", default="configs/capture_fixedwing_b33.yaml")
    ap.add_argument("--variant", default="b33_best")
    ap.add_argument("--suite", default="nominal", choices=sorted(SUITES))
    ap.add_argument("--seeds", nargs="+", type=int, default=[429101, 429102, 429103, 429104, 429105])
    ap.add_argument("--out", default="runs/b34_validation")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = settings(args.config)
    batch30.deep_update(base, batch30.VARIANTS.get(args.variant, {}))
    base["backend"] = "airlib"
    base.setdefault("wind_mps", 0.0)

    results = {}
    flat = []
    family = {}
    for name in SUITES[args.suite]:
        c = apply_condition(base, CONDITIONS[name])
        rows = []
        for seed in args.seeds:
            rows.extend(evaluate_capture(c, {"capture": None}, seed, "cpu"))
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
    # Combine all conditions in the requested suite.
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
        f.write("# B34 validation\n\n")
        f.write(f"config: `{args.config}`  \nvariant: `{args.variant}`  \n")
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
