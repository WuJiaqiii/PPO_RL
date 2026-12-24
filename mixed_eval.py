#!/usr/bin/env python3
"""Evaluate a fixed or PPO controller on mixed/hard conditions.

The regular validate.py only evaluates analytic controllers.  This helper
loads a trained residual PPO checkpoint when --training is supplied and runs
the same conditions/suite on CPU AirLib.
"""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import torch

import batch30
from follow.config import settings
from follow.capture import evaluate_capture
from follow.train_capture import models_capture
from validate import CONDITIONS, SUITES, apply_condition, aggregate


def main():
    ap = ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--variant", default="b33_best")
    ap.add_argument("--suite", default="mixed", choices=sorted(SUITES))
    ap.add_argument("--seeds", nargs="+", type=int, default=[429101, 429102, 429103, 429104, 429105])
    ap.add_argument("--training", default=None, help="PPO training folder containing state.pt")
    ap.add_argument("--model", default="best", choices=("best", "last"))
    ap.add_argument("--residual-scale", type=float, default=1.0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    device = "cpu"
    c = settings(args.config)
    batch30.deep_update(c, batch30.VARIANTS.get(args.variant, {}))
    c.update(backend="airlib", wind_mps=0.0)
    if args.training:
        models, steps = models_capture(Path(args.training), c, device, False)
        models = {"ppo": models[args.model]}
        label = args.name or f"ppo_{Path(args.training).parts[-3]}_{args.model}"
    else:
        models = {"capture": None}
        label = args.name or "baseline"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print("model", label, "conditions", SUITES[args.suite], flush=True)
    rows = []
    report = {}
    for cond in SUITES[args.suite]:
        cc = apply_condition(c, CONDITIONS[cond])
        cond_rows = []
        for seed in args.seeds:
            cond_rows.extend(evaluate_capture(
                cc, models, seed, device, residual_scale=args.residual_scale
            ))
        s = aggregate(cond_rows)
        report[cond] = s
        for r in cond_rows:
            r = dict(r)
            r["condition"] = cond
            rows.append(r)
        print(f"{cond:14s} {s['captured']:3d}/{s['n']:<3d} {s['rate']*100:5.1f}% "
              f"median={s['median_capture_s']}", flush=True)
    (out / f"{label}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / f"{label}.csv").write_text("", encoding="utf-8")
    if rows:
        with (out / f"{label}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
