#!/usr/bin/env python3
"""Record and visualize one B33 fixed-wing capture episode.

Example:
  python visualize.py --config configs/capture_fixedwing_b33.yaml \
    --variant b33_best --seed 429101 --family turns --profile ideal --depth 150 \
    --out runs/b34_visuals/turns_ideal150
"""
from argparse import ArgumentParser

import batch30
from follow.config import settings
from follow.visualize import record_episode, visualize_record


def main():
    ap = ArgumentParser()
    ap.add_argument("--config", default="configs/capture_fixedwing_b33.yaml")
    ap.add_argument("--variant", default="b33_best")
    ap.add_argument("--seed", type=int, default=429101)
    ap.add_argument("--family", default="turns")
    ap.add_argument("--profile", default="ideal", choices=["ideal", "native"])
    ap.add_argument("--depth", type=float, default=150.0)
    ap.add_argument("--out", default="runs/b34_visuals/turns_ideal150")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--max-seconds", type=float, default=30.0)
    ap.add_argument("--initial-speed", type=float, default=None)
    ap.add_argument("--target-speed", type=float, default=None)
    ap.add_argument("--condition", default=None)
    ap.add_argument("--no-3d", action="store_true")
    ap.add_argument("--no-gif", action="store_true")
    args = ap.parse_args()

    c = settings(args.config)
    batch30.deep_update(c, batch30.VARIANTS.get(args.variant, {}))
    c["backend"] = "airlib"
    c.setdefault("wind_mps", 0.0)
    if args.initial_speed is not None:
        c["campaign"]["initial_speed_mps"] = args.initial_speed
    if args.target_speed is not None:
        c["campaign"]["target_speed_mps"] = args.target_speed
    if args.condition:
        from validate import CONDITIONS, apply_condition
        if args.condition not in CONDITIONS:
            raise SystemExit(f"unknown condition: {args.condition}")
        c = apply_condition(c, CONDITIONS[args.condition])
    rec, summary = record_episode(
        c, args.seed, args.family, args.profile, args.depth,
        max_seconds=args.max_seconds,
    )
    out = visualize_record(
        rec, summary, args.out, fps=args.fps, render_3d=not args.no_3d,
        make_gifs=not args.no_gif,
    )
    print(f"episode captured={summary['captured']} time={summary['capture_time_s']} "
          f"min_range={summary['min_range_m']:.3f} max_load={summary['max_load_g']:.2f}g")
    print(f"artifacts: {out}")


if __name__ == "__main__":
    main()
