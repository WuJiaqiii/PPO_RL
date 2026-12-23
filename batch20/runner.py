"""Regression on the original random cases, then generalization to new depths."""

import argparse
import copy
import csv
from itertools import product
from pathlib import Path
from statistics import mean, median
import zipfile
import numpy as np
import torch
from follow.config import load, validate, integer
from follow.evaluate import write
from follow.batch16.runner import digest, lock
from follow.batch19.motion import FAMILIES
from .eval import simulate
from .approach import ARMS


def settings(path, smoke=False):
    c = load(path)
    base = load(c.pop("training"))
    validate(base)
    p, a = c["campaign"], c["approach"]
    seeds = p["heldout"] + p["development"] + a["seeds"]
    depths = a["depths"]
    families = p["families"] + p["unseen"]
    if not (
        a["seeds"]
        and p["heldout"]
        and len(set(seeds)) == len(seeds)
        and all(map(integer, seeds))
        and families
        and len(set(families)) == len(families)
        and set(families) <= set(FAMILIES)
        and depths
        and len(set(depths)) == len(depths)
        and all(5 <= d <= 100 for d in depths)
    ):
        raise ValueError("independent seeds, unique families and depths required")
    if not (
        0 < a["reference_mps"] < base["world"]["speed_limit"]
        and c["motion"]["loaded_ref_deg"] <= a["loaded_deg"] < 30
        and all(len(x) == 2 and 0 <= x[0] < x[1] for x in (a["drag_band"], a["fade_m"]))
    ):
        raise ValueError("approach controller limits")
    if not (
        all(map(integer, [p["samples"], a["samples"], p["seconds"], p["warmup_s"]]))
        and p["warmup_s"] < p["seconds"]
        and base["courses"][-1]["sensor"] != "position"
    ):
        raise ValueError("invalid camera course or timing")
    if smoke:
        p.update(samples=1, seconds=2, warmup_s=1, heldout=p["heldout"][:1])
        a.update(samples=1, seeds=a["seeds"][:1])
    return c, base


def post_hold(r, p):
    """Diagnostic only. At least 20 s remaining, 90% good after first hold."""
    if not float(r["complete"]) or r["acquired_s"] == "":
        return False
    start = max(50 * p["warmup_s"], round(50 * float(r["acquired_s"])))
    remaining = 50 * p["seconds"] - start
    bad = round(50 * float(r["bad_after_acquired_s"]))
    return remaining >= 1000 and 10 * bad <= remaining


def aggregate(rows, reference):
    def avg(k):
        vals = [float(x[k]) for x in rows if x[k] != ""]
        return mean(vals) if vals else ""

    times = [float(r["acquired_s"]) for r in rows if r["acquired_s"] != ""]
    changes = [int(float(r["success"])) - reference[key(r)] for r in rows]
    return dict(
        n=len(rows),
        success=avg("success"),
        complete=avg("complete"),
        wins=changes.count(1),
        losses=changes.count(-1),
        speed_fail=sum(r["failure"] == "speed" for r in rows),
        tilt_fail=sum(r["failure"] == "tilt" for r in rows),
        completed_miss=sum(float(r["complete"]) > float(r["success"]) for r in rows),
        acquired_by_warmup=avg("acquired_by_warmup"),
        never_acquired=len(rows) - len(times),
        post90_count=sum(r["post90"] for r in rows),
        misses_with_post90=sum(r["post90"] and not float(r["success"]) for r in rows),
        median_acquired_s=median(times) if times else "",
        score=avg("score"),
        penalized_mae=avg("penalized_mae"),
        position_rmse=avg("position_rmse"),
        max_speed=max(float(r["peak_speed"]) for r in rows),
        max_tilt=max(float(r["peak_tilt"]) for r in rows),
    )


def key(r):
    return int(r["seed"]), r["family"], int(r["slot"]), r["start"], float(r["depth"])


def report(directory, p, seeds, depths):
    rows = []
    fs = p["families"] + p["unseen"]
    for seed in seeds:
        with (directory / f"episodes_{seed}.csv").open() as f:
            cohort = list(csv.DictReader(f))
        obs = {
            (r["model"], *key(r)[:-1], key(r)[-1] if depths else None) for r in cohort
        }
        expected = set(
            product(
                ARMS,
                [seed],
                fs,
                range(p["samples"]),
                ("rest", "matched"),
                depths or [None],
            )
        )
        if len(cohort) != len(expected) or obs != expected:
            raise ValueError(f"unpaired cases for {seed}")
        for r in cohort:
            r["post90"] = post_hold(r, p)
        rows.extend(cohort)
    ref = {key(r): int(float(r["success"])) for r in rows if r["model"] == "F7"}
    summary = []
    details = []
    for model in ARMS:
        arm = [r for r in rows if r["model"] == model]
        summary.append(dict(model=model, depth="all", **aggregate(arm, ref)))
        for depth in sorted({float(r["depth"]) for r in arm}):
            sub = [r for r in arm if float(r["depth"]) == depth]
            summary.append(dict(model=model, depth=depth, **aggregate(sub, ref)))
            for f in fs:
                part = [r for r in sub if r["family"] == f]
                if part:
                    details.append(
                        dict(model=model, depth=depth, family=f, **aggregate(part, ref))
                    )
    write(directory / "summary.csv", summary)
    write(directory / "families.csv", details)
    for row in summary:
        if row["depth"] == "all":
            print(
                f'{row["model"]}: success {row["success"]:.2%}, speed failures {row["speed_fail"]}, gains/losses {row["wins"]}/{row["losses"]}'
            )


def pack(root):
    dest = root / "batch20_lite.zip"
    tmp = dest.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.write(root / "manifest.json", "manifest.json")
        for split in ("regression", "sweep"):
            for f in sorted((root / split).glob("*.csv")):
                if not f.is_symlink() and (
                    f.name in ("summary.csv", "families.csv")
                    or f.match("episodes_*.csv")
                ):
                    z.write(f, f.relative_to(root))
    tmp.replace(dest)
    print(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=["all", "regression", "sweep", "pack"], nargs="?", default="all"
    )
    parser.add_argument("--out", type=Path, default=Path("runs/b20"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--config", default="configs/ablation/b20.yaml")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root = args.out / ("smoke" if args.smoke else "full")
    if args.mode == "pack":
        if not (root / "manifest.json").exists():
            parser.error("missing campaign")
        return pack(root)
    c, base = settings(args.config, args.smoke)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable, use DEVICE=cpu")
    if device.type == "cpu":
        torch.set_num_threads(1)
    if args.smoke:
        print("SMOKE ONLY. Do not interpret these scores.")
    root.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).resolve().parents[1]
    code = {
        str(f.relative_to(src)): digest(f)
        for d in ["batch20", "follow"]
        for f in (src / d).rglob("*.py")
    }
    lock(
        root / "manifest.json",
        dict(
            config=c,
            base=base,
            device=str(device),
            numpy=np.__version__,
            torch=str(torch.__version__),
            code=code,
            arms=ARMS,
        ),
    )
    for split in (["regression", "sweep"] if args.mode == "all" else [args.mode]):
        cfg = copy.deepcopy(c)
        a, p = cfg["approach"], cfg["campaign"]
        seeds = p["heldout"]
        depths = None
        if split == "sweep":
            p["samples"] = a["samples"]
            seeds = a["seeds"]
            depths = a["depths"]
        directory = root / split
        directory.mkdir(exist_ok=True)
        for i, seed in enumerate(seeds, 1):
            path = directory / f"episodes_{seed}.csv"
            print(f"{split} {i}/{len(seeds)} seed={seed}", flush=True)
            if not path.exists():
                write(path, simulate(cfg, base, split, seed, device))
        report(directory, p, seeds, depths)
    pack(root)
