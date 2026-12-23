"""AirLib filter check on fresh trajectories and independently seeded camera jitter."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import torch

from batch24 import key
from batch25 import protocol, run
from follow.airlib import LIB
from follow.io import digest, lock, write

NAMES = ("preview", "accel_fast")
SEEDS = (426101, 426102)
SIGMAS = (0., .25)


def setup(name, sigma):
    c = protocol("full", 8, name)
    c.update(center_sigma_px=sigma, quality=True)
    c["long_range"].update(native=[60], ideal=[150,250], samples=2, seeds=list(SEEDS))
    return c


def collect(files, c, names=NAMES):
    p = c["long_range"]
    expected = {(str(seed), profile, str(depth), family, str(slot), start)
                for seed in p["seeds"] for profile in ("native", "ideal")
                for depth in p[profile] for slot in range(p["samples"])
                for family in c["campaign"]["families"] + c["campaign"]["unseen"]
                for start in ("rest", "matched")}
    groups = {name:{} for name in names}
    for path in files:
        with path.open() as f:
            for r in csv.DictReader(f):
                g = groups[r["model"]]
                k = key(r)
                if k in g:
                    raise ValueError("duplicate trial")
                g[k] = r
    for g in groups.values():
        if g.keys() != expected:
            raise ValueError("incomplete validation")
    return groups


def summarize(groups, sigma):
    baseline = groups["preview"]
    for name,g in groups.items():
        for label in ["all", *sorted({r["family"] for r in baseline.values()})]:
            pairs = [(baseline[k],r) for k,r in g.items() if label in ("all",r["family"])]
            common = [(a,b) for a,b in pairs if float(a["success_300"]) and float(b["success_300"])]
            row = dict(center_sigma_px=sigma,model=name,family=label,n=len(pairs),
                       success=sum(int(float(b["success_300"])) for a,b in pairs),
                       over=sum(float(b["over_s"])>0 for a,b in pairs),
                       peak=max(float(b["peak_speed"]) for a,b in pairs),common=len(common))
            for field in ("rmse_300","body_rate_rms","command_delta_rms"):
                row[field] = mean(float(b[field]) for a,b in common) if common else ""
                row["delta_"+field] = mean(float(b[field])-float(a[field]) for a,b in common) if common else ""
            row["median_delay_s"] = median(float(b["acquired_s"])-float(a["acquired_s"]) for a,b in common) if common else ""
            yield row


def execute(names, seeds, setup_fn, path, source):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path(path))
    parser.add_argument("--jobs",type=int,choices=range(1,9),default=8)
    args = parser.parse_args()
    root = args.out
    root.mkdir(parents=True,exist_ok=True)
    files = [Path(f) for f in ("batch23.py","batch24.py","batch25.py","batch26.py","filter_trials.py","native/airlib.cpp")]
    files.extend(Path("follow").glob("*.py"))
    if source != "batch26.py":
        files.append(Path(source))
    configs = {str(s):{m:setup_fn(m,s) for m in names} for s in SIGMAS}
    lock(root/"manifest.json",dict(configs=configs,airlib=digest(LIB),torch=str(torch.__version__),
                                    numpy=np.__version__,code={str(f):digest(f) for f in files}))
    jobs = []
    for sigma in SIGMAS:
        folder = root / f"sigma{sigma}"
        folder.mkdir(exist_ok=True)
        jobs.extend((folder,configs[str(sigma)][m],m,seed) for seed in seeds for m in names)
    with ProcessPoolExecutor(args.jobs,mp_context=get_context("spawn")) as pool:
        paths = list(pool.map(run,jobs))
    stats = []
    for sigma in SIGMAS:
        group = collect([f for f in paths if f.parent.name==f"sigma{sigma}"],setup_fn("preview",sigma),names)
        stats.extend(summarize(group,sigma))
    write(root/"paired.csv",stats)
    for r in stats:
        if r["family"]=="all":
            print(r)
    with ZipFile(root/"results.tmp","w",ZIP_DEFLATED) as z:
        for file in [*paths,root/"manifest.json",root/"paired.csv"]:
            z.write(file,file.relative_to(root))
    (root/"results.tmp").replace(root/(Path(source).stem+"_lite.zip"))
