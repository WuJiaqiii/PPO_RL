"""High-speed quad, 1 m sphere first-entry capture benchmark."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from follow.capture import evaluate_capture
from follow.io import digest, lock, write
from follow.runner import settings
from follow.train_capture import models_capture, train_capture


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
                    peak_speed=max(float(r["peak_speed"]) for r in group),
                    peak_tilt=max(float(r["peak_tilt"]) for r in group),
                    over_cases=sum(float(r["over_s"]) > 0 for r in group),
                    failures=";".join(f"{k}:{v}" for k, v in sorted(failures.items())),
                )
            )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("pilot", "full", "train", "eval", "all"), default="pilot", nargs="?")
    ap.add_argument("--config", default="configs/capture_highspeed.yaml")
    ap.add_argument("--out", type=Path, default=Path("runs/b28"))
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--backend", choices=("torch", "airlib"), default="torch")
    ap.add_argument("--wind-mps", type=float, default=0.0)
    ap.add_argument("--train-seed", type=int, default=None)
    args = ap.parse_args()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    elif not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; use --device cpu")
    c = settings(args.config)
    if args.train_seed is not None:
        c["long_range"]["fit"]["seed"] = args.train_seed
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
    elif args.seed is not None:
        c["long_range"]["seeds"] = [args.seed]
    root = args.out / args.mode
    root.mkdir(parents=True, exist_ok=True)
    files = [Path("batch28.py"), *Path("follow").glob("*.py"), Path("configs/capture_highspeed.yaml")]
    lock(
        root / "manifest.json",
        dict(
            config=c,
            torch=str(torch.__version__),
            numpy=__import__("numpy").__version__,
            code={str(f): digest(f) for f in files},
        ),
    )
    folder = root / "training"
    source_folder = args.out / "train" / "training" if args.mode == "eval" else folder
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
    archive = root / "batch28_lite.zip"
    with ZipFile(archive.with_suffix(".tmp"), "w", ZIP_DEFLATED) as z:
        for file in [root / "manifest.json", root / "summary.csv", *sorted(root.glob("episodes_*.csv"))]:
            z.write(file, file.name)
    archive.with_suffix(".tmp").replace(archive)
    print(archive)


if __name__ == "__main__":
    main()
