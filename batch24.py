"""Frozen-controller holdout and matched wind sensitivity study."""
import argparse
import csv
from pathlib import Path
from statistics import median, mean
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import torch
from batch23 import protocol, PLANS
from follow.airlib import LIB
from follow.evaluate import evaluate
from follow.io import digest, lock, write
from follow.runner import report


def config(mode, wind):
    c = protocol("pilot" if mode == "pilot" else "holdout")
    preview = PLANS["preview"].copy()
    reactive = preview.copy()
    reactive[1] = 0.
    c.update(wind_mps=wind, speed_plan={
        "F7-start": PLANS["F7-start"], "reactive": reactive, "preview": preview})
    return c


def key(r):
    return tuple(r[k] for k in ("seed","profile","depth","family","slot","start"))


def summarize(rows, window, wind):
    groups = {m: {} for m in ("F7-start","reactive","preview")}
    for r in rows:
        g = groups[r["model"]]
        if key(r) in g:
            raise ValueError("duplicate episode")
        g[key(r)] = r
    ref = groups["F7-start"]
    if not ref or any(g.keys() != ref.keys() for g in groups.values()):
        raise ValueError("incomplete pairing")
    result = []
    for name, g in groups.items():
        for other in (["F7-start","reactive"] if name == "preview" else ["F7-start"]):
            base = groups[other]
            delta = [float(r["acquired_s"])-float(base[k]["acquired_s"])
                     for k,r in g.items() if r["acquired_s"] and base[k]["acquired_s"]]
            def overs(x):
                return float(x["over_s"]) > 0
            success = f"success_{window}"
            rmse = [float(r[f"rmse_{window}"]) for r in g.values() if float(r[success])]
            result.append(dict(wind_scale=wind, model=name, reference=other, n=len(g),
                successes=sum(int(float(r[success])) for r in g.values()),
                strict_successes=sum(int(float(r["strict_"+success])) for r in g.values()),
                over_cases=sum(overs(r) for r in g.values()),
                avoided=sum(overs(base[k]) and not overs(r) for k,r in g.items()),
                new_over=sum(not overs(base[k]) and overs(r) for k,r in g.items()),
                peak_mps=max(float(r["peak_speed"]) for r in g.values()),
                max_continuous_s=max(float(r["max_over_s"]) for r in g.values()),
                common_acquired=len(delta), median_delta_s=median(delta) if delta else "",
                mean_success_rmse_m=mean(rmse) if rmse else ""))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pilot","holdout","stress","all"], nargs="?", default="pilot")
    parser.add_argument("--out", type=Path, default=Path("runs/b24"))
    a = parser.parse_args()
    torch.set_num_threads(1)
    sources = [Path(x) for x in ("batch23.py","batch24.py","native/airlib.cpp")]
    sources.extend(Path("follow").glob("*.py"))
    meta = dict(torch=str(torch.__version__), numpy=np.__version__, airlib=digest(LIB),
                code={str(f):digest(f) for f in sources})
    for mode in (["holdout","stress"] if a.mode == "all" else [a.mode]):
        wind = 8 if mode == "stress" else 4
        c = config(mode, wind)
        folder = a.out / mode
        folder.mkdir(parents=True, exist_ok=True)
        lock(folder/"manifest.json", dict(config=c, **meta))
        rows = []
        p = c["long_range"]
        models = dict.fromkeys(c["speed_plan"])
        for seed in p["seeds"]:
            path = folder/f"episodes_{seed}.csv"
            if not path.exists():
                print(mode, seed)
                write(path, evaluate(c, models, seed, torch.device("cpu")))
            with path.open() as f:
                rows.extend(csv.DictReader(f))
        report(folder, c, models)
        stats = summarize(rows, p["windows_s"][-1], wind)
        write(folder/"paired.csv", stats)
        for r in stats:
            print(r["model"], r["reference"], r["successes"], r["over_cases"], r["median_delta_s"])
        archive = folder/"batch24_lite.zip"
        with ZipFile(archive.with_suffix(".tmp"), "w", ZIP_DEFLATED) as z:
            for f in [folder/"manifest.json", *sorted(folder.glob("*.csv"))]:
                z.write(f, f.name)
        archive.with_suffix(".tmp").replace(archive)
        print(archive)


if __name__ == "__main__":
    main()
