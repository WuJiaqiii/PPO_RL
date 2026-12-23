"""Paired AirLib controller ablation. All controllers use identical scene draws."""
import argparse
import csv
import json
import zipfile
from pathlib import Path
from statistics import median
import numpy as np
import torch
from follow.airlib import LIB
from follow.evaluate import evaluate
from follow.io import digest, lock, write
from follow.runner import report, settings

# base speed, forecast horizon, trigger speed, reduction gain, minimum budget
PLANS = {
    "F7-start": [7., 0., 0., 0., 7.],
    "fixed65": [6.5, 0., 0., 0., 6.5],
    "preview": [7., .4, 7.15, 2., 5.0],
}


def protocol(mode):
    c = settings("configs/follow.yaml")
    c.update(backend="airlib", wind_mps=4., speed_plan=PLANS)
    c["soft_speed"] = dict(hard_mps=9.0, ticks=50)
    p = c["long_range"]
    if mode == "pilot":
        p.update(samples=1, seeds=[419101], native=[60], ideal=[250],
                 acquire_s=150, windows_s=[30], fixed_s=30, warmup_s=5, shift_s=15)
    elif mode == "holdout":
        p["seeds"] = [423101, 423102, 423103, 423104]
    return c


def paired(folder, c):
    p = c["long_range"]
    key = "success_" + str(p["windows_s"][-1])
    rows = []
    for seed in p["seeds"]:
        with (folder / f"episodes_{seed}.csv").open() as f:
            rows.extend(csv.DictReader(f))

    def identity(r):
        return tuple(r[k] for k in ("seed","profile","depth","family","slot","start"))

    base = {identity(r): r for r in rows if r["model"] == "F7-start"}
    summary = []
    for name in PLANS:
        for label in ["all", *c["campaign"]["families"], *c["campaign"]["unseen"]]:
            group = [r for r in rows if r["model"] == name and label in ("all", r["family"])]
            delta, time_diff = [], []
            for r in group:
                b = base[identity(r)]
                delta.append(float(r[key])-float(b[key]))
                if r["acquired_s"] and b["acquired_s"]:
                    time_diff.append(float(r["acquired_s"])-float(b["acquired_s"]))
            speeds = [r for r in group if r["failure"] == "speed"]
            summary.append(dict(model=name, family=label, n=len(group),
                successes=int(sum(float(r[key]) for r in group)),
                strict_successes=int(sum(float(r["strict_"+key]) for r in group)),
                rescued=sum(r["strict_failure"]=="speed" and bool(float(r[key])) for r in group),
                over_cases=sum(float(r["over_s"])>0 for r in group),
                hard_fail=sum(bool(float(r["hard_hit"])) for r in speeds),
                sustained_fail=sum(not float(r["hard_hit"]) for r in speeds),
                max_over_s=max(float(r["max_over_s"]) for r in group),
                speed_fail=len(speeds), early_speed=sum(float(r["seconds"]) <= 5 for r in speeds),
                timeout=sum(r["failure"]=="timeout" for r in group),
                wins=delta.count(1), losses=delta.count(-1), common_acquired=len(time_diff),
                median_delta_s=median(time_diff) if time_diff else "",
                peak_mps=max(float(r["peak_speed"]) for r in group)))
            if label == "all":
                print(summary[-1])
    write(folder / "paired.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pilot","full","holdout"], nargs="?", default="pilot")
    parser.add_argument("--out", type=Path, default=Path("runs/b23_soft"))
    a = parser.parse_args()
    torch.set_num_threads(1)
    c = protocol(a.mode)
    folder = a.out / a.mode
    folder.mkdir(parents=True, exist_ok=True)
    files = [Path("batch23.py"), Path("native/airlib.cpp"), *Path("follow").glob("*.py")]
    lock(folder / "manifest.json", dict(config=c, torch=str(torch.__version__),
        numpy=np.__version__, airlib=digest(LIB), code={str(f):digest(f) for f in files}))
    for seed in c["long_range"]["seeds"]:
        path = folder / f"episodes_{seed}.csv"
        if not path.exists():
            print("Running", a.mode, seed)
            write(path, evaluate(c, dict.fromkeys(PLANS), seed, torch.device("cpu")))
    report(folder, c, PLANS)
    paired(folder, c)
    archive = folder / "batch23_lite.zip"
    with zipfile.ZipFile(archive.with_suffix(".tmp"), "w", zipfile.ZIP_DEFLATED) as z:
        for file in [folder/"manifest.json", *sorted(folder.glob("*.csv"))]:
            z.write(file, file.name)
    archive.with_suffix(".tmp").replace(archive)
    print(archive)


if __name__ == "__main__":
    main()
