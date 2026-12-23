"""Paired preview filter ablations on development trajectories."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import torch
from batch24 import config, key
from follow.airlib import LIB
from follow.evaluate import evaluate
from follow.io import digest, lock, write

VARIANTS = {
    "preview": {},
    "load_fast": {"disturbance_tau": .10},
    "accel_fast": {"accel_tau": .04},
    "both_fast": {"disturbance_tau": .10, "accel_tau": .04},
}


def protocol(mode, wind, name):
    c = config("holdout", wind)
    c["control"].update(VARIANTS[name])
    c["speed_plan"] = {name: c["speed_plan"]["preview"]}
    p = c["long_range"]
    p["seeds"] = [419101] if mode == "pilot" else [419101,419102,419103,419104]
    if mode == "pilot":
        p.update(samples=2, native=[60], ideal=[250], acquire_s=180,
                 windows_s=[60], fixed_s=60, shift_s=30, warmup_s=10)
    return c


def run(job):
    folder, c, name, seed = job
    torch.set_num_threads(1)
    file = folder / f"{name}_{seed}.csv"
    if not file.exists():
        rows = evaluate(c, {name:None}, seed, torch.device("cpu"))
        write(file, rows)
    return file


def summarize(rows, w):
    groups = {name:{} for name in VARIANTS}
    for r in rows:
        group = groups[r["model"]]
        k = key(r)
        if k in group:
            raise ValueError("duplicate trial")
        group[k] = r
    base = groups["preview"]
    if not base or any(g.keys()!=base.keys() for g in groups.values()):
        raise ValueError("unpaired trial")
    for name,g in groups.items():
        for family in ["all", *sorted({r["family"] for r in base.values()})]:
            pairs = [(base[k],r) for k,r in g.items() if family in ("all",r["family"])]
            success = f"success_{w}"
            rmse = f"rmse_{w}"
            common = [(a,b) for a,b in pairs if float(a[success]) and float(b[success])]
            diff = [float(b[rmse])-float(a[rmse]) for a,b in common]
            yield dict(model=name, family=family,n=len(pairs),
                successes=sum(int(float(b[success])) for a,b in pairs),
                over=sum(float(b["over_s"])>0 for a,b in pairs),
                peak=max(float(b["peak_speed"]) for a,b in pairs),
                common=len(common),mean_rmse=mean(float(b[rmse]) for a,b in common) if common else "",
                delta_rmse=mean(diff) if common else "", improved=sum(d<0 for d in diff),
                median_delay=median(float(b["acquired_s"])-float(a["acquired_s"]) for a,b in common) if common else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("pilot","full"), nargs="?",default="pilot")
    ap.add_argument("--wind", type=int, choices=(4,8), default=8)
    ap.add_argument("--jobs", type=int, choices=range(1,9),default=4)
    ap.add_argument("--out",type=Path,default=Path("runs/b25"))
    a = ap.parse_args()
    folder = a.out/a.mode/f"wind{a.wind}"
    folder.mkdir(parents=True,exist_ok=True)
    configs = {name:protocol(a.mode,a.wind,name) for name in VARIANTS}
    c = configs["preview"]
    p = c["long_range"]
    files = [Path(f) for f in ("batch25.py","batch24.py","batch23.py","native/airlib.cpp")]
    files.extend(Path("follow").glob("*.py"))
    lock(folder/"manifest.json",dict(configs=configs,airlib=digest(LIB),torch=str(torch.__version__),
                                    numpy=np.__version__,code={str(f):digest(f) for f in files}))
    jobs = [(folder,cfg,name,seed) for seed in p["seeds"] for name,cfg in configs.items()]
    with ProcessPoolExecutor(a.jobs,mp_context=get_context("spawn")) as pool:
        paths = list(pool.map(run,jobs))
    rows = []
    for path in paths:
        with path.open() as f:
            rows.extend(csv.DictReader(f))
    stats = list(summarize(rows,p["windows_s"][-1]))
    write(folder/"paired.csv",stats)
    for r in stats:
        if r["family"]=="all":
            print(r)
    with ZipFile(folder/"results.tmp","w",ZIP_DEFLATED) as z:
        for path in [*paths,folder/"paired.csv",folder/"manifest.json"]:
            z.write(path,path.name)
    (folder/"results.tmp").replace(folder/"batch25_lite.zip")


if __name__ == "__main__":
    main()
