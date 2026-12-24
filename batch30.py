"""Fixed-wing guidance/camera ablation runner (Batch30/31)."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from follow.capture import evaluate_capture
from follow.io import digest, lock, write
from follow.config import settings
from follow.train_capture import models_capture, train_capture


VARIANTS = {
    "b33_best": {},
    "e0_fixed": {},
    "e0_shadow": {"diagnostics": {"shadow": True}},
    "e1_pd": {"world": {"camera": {"mode": "world"}}, "capture": {"guidance": "pd"}},
    "e1_pp": {"world": {"camera": {"mode": "world"}}, "capture": {"guidance": "pp"}},
    "e1_pn": {"world": {"camera": {"mode": "world"}}, "capture": {"guidance": "pn"}},
    "e1_pn_2d": {"world": {"camera": {"mode": "world"}}, "capture": {"guidance": "pn", "pn_vertical_gain": 0.0}},
    "e1_apn": {"world": {"camera": {"mode": "world"}}, "capture": {"guidance": "apn"}},
    "e1_apn_2d": {"world": {"camera": {"mode": "world"}}, "capture": {"guidance": "apn", "pn_vertical_gain": 0.0}},
    "e1_terminal": {"world": {"camera": {"mode": "world"}}, "capture": {"guidance": "apn_terminal"}},
    "e1_terminal_2d": {"world": {"camera": {"mode": "world"}}, "capture": {"guidance": "apn_terminal", "pn_vertical_gain": 0.0}},
    "e1_terminal_speed": {"world": {"camera": {"mode": "world"}}, "capture": {"guidance": "apn_terminal", "terminal_speed_control": True}},
    "e2_world": {"world": {"camera": {"mode": "world"}}, "capture": {"guidance": "apn_terminal"}},
    "e2_body": {"world": {"camera": {"mode": "body"}}, "capture": {"guidance": "apn_terminal"}},
    "e2_gimbal": {"world": {"camera": {"mode": "gimbal"}}, "capture": {"guidance": "apn_terminal"}},
    "e2_gimbal_pd": {"world": {"camera": {"mode": "gimbal"}}, "capture": {"guidance": "pd"}},
    "e2_gimbal_apn": {"world": {"camera": {"mode": "gimbal"}}, "capture": {"guidance": "apn"}},
    "e2_gimbal_pn": {"world": {"camera": {"mode": "gimbal"}}, "capture": {"guidance": "pn"}},
    "e2_gimbal_pp": {"world": {"camera": {"mode": "gimbal"}}, "capture": {"guidance": "pp"}},
    "e2_gimbal_apn_speed": {
        "world": {"camera": {"mode": "gimbal"}},
        "capture": {"guidance": "apn", "approach_speed_control": True},
    },
    "e2_gimbal_apn_fov3": {
        "world": {"camera": {"mode": "gimbal"}},
        "capture": {"guidance": "apn", "fov_assist_gain": 3.0},
    },
    "e2_gimbal_apn_fov6": {
        "world": {"camera": {"mode": "gimbal"}},
        "capture": {"guidance": "apn", "fov_assist_gain": 6.0},
    },
    "e2_gimbal_apn_speed_fov6": {
        "world": {"camera": {"mode": "gimbal"}},
        "capture": {"guidance": "apn", "approach_speed_control": True, "fov_assist_gain": 6.0},
    },
    "e2_servo_apn_ff": {
        "world": {"camera": {"mode": "gimbal_servo", "gimbal_servo_feedforward": 1.0}},
        "capture": {"guidance": "apn"},
    },
    "e2_servo_apn_ff_speed_fov6": {
        "world": {"camera": {"mode": "gimbal_servo", "gimbal_servo_feedforward": 1.0}},
        "capture": {"guidance": "apn", "approach_speed_control": True, "fov_assist_gain": 6.0},
    },
    "e2_servo_fast_approach100": {
        "world": {"camera": {
            "mode": "gimbal_servo", "gimbal_servo_feedforward": 1.0,
            "gimbal_servo_rate_deg_s": 180.0,
            "gimbal_servo_accel_deg_s2": 900.0,
            "gimbal_servo_gain": 12.0,
        }},
        "capture": {"guidance": "apn", "approach_speed_control": True, "approach_range_m": 100.0},
    },
    "stress_target90": {"campaign": {"target_speed_mps": 90.0}},
    "stress_target110": {"campaign": {"target_speed_mps": 110.0}},
    "stress_target110_m8": {"campaign": {"target_speed_mps": 110.0}, "capture": {"approach_margin_mps": 8.0}},
    "stress_init80": {"campaign": {"initial_speed_mps": 80.0}},
    "stress_init120": {"campaign": {"initial_speed_mps": 120.0}},
    "stress_yaw30": {"campaign": {"initial_attitude_deg": [0.0, 0.0, 30.0]}},
    "stress_yaw60": {"campaign": {"initial_attitude_deg": [0.0, 0.0, 60.0]}},
    "stress_roll20": {"campaign": {"initial_attitude_deg": [20.0, 0.0, 0.0]}},
    "stress_pitch20": {"campaign": {"initial_attitude_deg": [0.0, 20.0, 0.0]}},
    "stress_offset2": {"campaign": {"initial_offset_scale": 2.0}},
    "stress_wind10": {"wind_mps": 10.0},
    "stress_yaw30_bodyvel": {"campaign": {"initial_attitude_deg": [0.0, 0.0, 30.0], "initial_velocity_aligned": True}},
    "stress_yaw60_bodyvel": {"campaign": {"initial_attitude_deg": [0.0, 0.0, 60.0], "initial_velocity_aligned": True}},
    "e2_servo_apn_ff05": {
        "world": {"camera": {"mode": "gimbal_servo", "gimbal_servo_feedforward": 0.5}},
        "capture": {"guidance": "apn"},
    },
    "e2_servo_apn_ff15": {
        "world": {"camera": {"mode": "gimbal_servo", "gimbal_servo_feedforward": 1.5}},
        "capture": {"guidance": "apn"},
    },
    "e2_servo_fast_ff": {
        "world": {"camera": {
            "mode": "gimbal_servo", "gimbal_servo_feedforward": 1.0,
            "gimbal_servo_rate_deg_s": 180.0,
            "gimbal_servo_accel_deg_s2": 900.0,
            "gimbal_servo_gain": 12.0,
        }},
        "capture": {"guidance": "apn"},
    },
    "e2_servo_apn_fov6": {
        "world": {"camera": {"mode": "gimbal_servo"}},
        "capture": {"guidance": "apn", "fov_assist_gain": 6.0},
    },
    "e2_gimbal_terminal_speed": {
        "world": {"camera": {"mode": "gimbal"}},
        "capture": {"guidance": "apn_terminal", "terminal_speed_control": True},
    },
    "e2_servo_pd": {"world": {"camera": {"mode": "gimbal_servo"}}, "capture": {"guidance": "pd"}},
    "e2_servo_pp": {"world": {"camera": {"mode": "gimbal_servo"}}, "capture": {"guidance": "pp"}},
    "e2_servo_pn": {"world": {"camera": {"mode": "gimbal_servo"}}, "capture": {"guidance": "pn"}},
    "e2_servo_apn": {"world": {"camera": {"mode": "gimbal_servo"}}, "capture": {"guidance": "apn"}},
    "e2_servo_terminal": {"world": {"camera": {"mode": "gimbal_servo"}}, "capture": {"guidance": "apn_terminal"}},
    "e2_servo_terminal_speed": {
        "world": {"camera": {"mode": "gimbal_servo"}},
        "capture": {"guidance": "apn_terminal", "terminal_speed_control": True},
    },
    "e3_ppo": {
        "world": {"camera": {"mode": "gimbal"}},
        "capture": {"guidance": "apn_terminal", "reward": {"fov_weight": 0.2}},
    },
    "e3_ppo_apn": {
        "world": {"camera": {"mode": "gimbal"}},
        "capture": {"guidance": "apn", "reward": {"fov_weight": 0.2}},
    },
    "e3_ppo_servo_apn": {
        "world": {"camera": {"mode": "gimbal_servo"}},
        "capture": {"guidance": "apn", "reward": {"fov_weight": 0.2}},
    },
    "e3_ppo_b33": {
        "world": {"camera": {
            "mode": "gimbal_servo", "gimbal_servo_feedforward": 1.0,
            "gimbal_servo_rate_deg_s": 180.0,
            "gimbal_servo_accel_deg_s2": 900.0,
            "gimbal_servo_gain": 12.0,
        }},
        "capture": {"guidance": "apn", "approach_speed_control": True, "approach_range_m": 100.0, "approach_margin_mps": 8.0, "reward": {"fov_weight": 0.2}},
    },
    "e3_ppo_servo_fast_apn": {
        "world": {"camera": {
            "mode": "gimbal_servo", "gimbal_servo_feedforward": 1.0,
            "gimbal_servo_rate_deg_s": 180.0,
            "gimbal_servo_accel_deg_s2": 900.0,
            "gimbal_servo_gain": 12.0,
        }},
        "capture": {"guidance": "apn", "reward": {"fov_weight": 0.2}},
    },
    "e3_ppo_b37": {},
    "e3_ppo_b38_ppn": {},
    "e3_ppo_pd": {
        "world": {"camera": {"mode": "gimbal"}},
        "capture": {"guidance": "pd", "reward": {"fov_weight": 0.2}},
    },
}


def deep_update(dst, src):
    for key, value in src.items():
        if isinstance(value, dict):
            deep_update(dst.setdefault(key, {}), value)
        else:
            dst[key] = value
    return dst


def summarize(rows, names):
    groups = defaultdict(list)
    for row in rows:
        for label in ("all", row["family"]):
            groups[row["model"], label].append(row)
    out = []
    for name in names:
        for label in ("all", *sorted({r["family"] for r in rows if r["model"] == name})):
            group = groups[name, label]
            if not group:
                continue
            captured = [str(r["captured"]).lower() == "true" for r in group]
            times = [float(r["capture_s"]) for r, ok in zip(group, captured) if ok]
            failures = {}
            for r, ok in zip(group, captured):
                if not ok:
                    failures[r["failure"]] = failures.get(r["failure"], 0) + 1
            out.append(
                dict(
                    model=name,
                    family=label,
                    n=len(group),
                    captured=sum(captured),
                    capture_rate=mean(captured),
                    median_capture_s=median(times) if times else "",
                    mean_min_distance=mean(float(r["min_distance"]) for r in group),
                    mean_fov_margin_min=mean(float(r["fov_margin_min"]) for r in group),
                    mean_visible_fraction=mean(float(r["visible_fraction"]) for r in group),
                    peak_speed=max(float(r["peak_speed"]) for r in group),
                    peak_tilt=max(float(r["peak_tilt"]) for r in group),
                    over_cases=sum(float(r["over_s"]) > 0 for r in group),
                    failures=";".join(f"{k}:{v}" for k, v in sorted(failures.items())),
                )
            )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("pilot", "full", "train", "eval", "all"), default="full", nargs="?")
    ap.add_argument("--config", default="configs/capture_fixedwing.yaml")
    ap.add_argument("--out", type=Path, default=Path("runs/b30"))
    ap.add_argument("--variant", default="e1_pd", choices=sorted(VARIANTS))
    ap.add_argument("--list-variants", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--backend", choices=("torch", "airlib"), default="airlib")
    ap.add_argument("--wind-mps", type=float, default=0.0)
    ap.add_argument("--train-seed", type=int, default=None)
    args = ap.parse_args()
    if args.list_variants:
        for name, overrides in VARIANTS.items():
            print(name, overrides)
        return
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    elif not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; use --device cpu")
    c = settings(args.config)
    deep_update(c, VARIANTS[args.variant])
    if args.train_seed is not None:
        c["long_range"]["fit"]["seed"] = args.train_seed
    if args.backend != "airlib":
        raise SystemExit("Batch30 fixed-wing requires --backend airlib")
    if args.backend == "airlib":
        if args.device != "cpu":
            raise SystemExit("AirLib requires --device cpu")
        c.update(backend="airlib", wind_mps=args.wind_mps)
    if args.mode == "pilot":
        c["long_range"].update(
            seeds=[args.seed or 428101], samples=1, acquire_s=40, windows_s=[40],
            fixed_s=40, warmup_s=10, shift_s=20,
        )
        c["campaign"]["families"] = ["retain", "turns"]
        c["campaign"]["unseen"] = []
    elif args.seeds:
        c["long_range"]["seeds"] = list(args.seeds)
    elif args.seed is not None:
        c["long_range"]["seeds"] = [args.seed]
    root = args.out / args.variant / args.mode
    root.mkdir(parents=True, exist_ok=True)
    files = [Path("batch30.py"), *Path("follow").glob("*.py"), Path(args.config)]
    lock(
        root / "manifest.json",
        dict(
            config=c,
            variant=args.variant,
            torch=str(torch.__version__),
            numpy=__import__("numpy").__version__,
            code={str(f): digest(f) for f in files},
        ),
    )
    folder = root / "training"
    source_folder = args.out / args.variant / "train" / "training" if args.mode == "eval" else folder
    names = ["capture"]
    if args.mode in ("train", "all"):
        train_capture(folder, c, device)
    if args.mode in ("train", "eval", "all") and (source_folder / "state.pt").exists():
        models, steps = models_capture(source_folder, c, device, False)
        names.extend(k for k in models if k != "capture")
    else:
        models = {"capture": None}
    if args.models:
        wanted = set(args.models) | {"capture"}
        models = {k: v for k, v in models.items() if k in wanted}
        names = [k for k in names if k in models]
    rows = []
    for seed in c["long_range"]["seeds"]:
        path = root / f"episodes_{seed}.csv"
        if not path.exists():
            print("running", args.mode, seed, list(models), flush=True)
            write(path, evaluate_capture(c, models, seed, device))
        with path.open() as f:
            rows.extend(csv.DictReader(f))
    stats = summarize(rows, list(models))
    write(root / "summary.csv", stats)
    for row in stats:
        print(row, flush=True)
    archive = root / "batch30_lite.zip"
    with ZipFile(archive.with_suffix(".tmp"), "w", ZIP_DEFLATED) as z:
        for file in [root / "manifest.json", root / "summary.csv", *sorted(root.glob("episodes_*.csv"))]:
            z.write(file, file.name)
    archive.with_suffix(".tmp").replace(archive)
    print(archive)


if __name__ == "__main__":
    main()
