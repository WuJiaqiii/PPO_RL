"""Paired controller selection, then independent evaluation without re-selection."""

import argparse
from pathlib import Path
import zipfile
import numpy as np
import torch
from ..config import load, validate, integer
from ..batch16.runner import lock, digest
from ..evaluate import write
from .experiment import simulate, LEVEL
from .motion import FAMILIES
from .report import report, paired


def settings(config, smoke, ppo):
    c = load(config)
    base = load(c.pop("training"))
    validate(base)
    p = c["campaign"]
    if ppo:
        p["candidates"].append("M6_PPO")
    fs = p["families"] + p["unseen"]
    seeds = p["development"] + p["heldout"]
    if (
        not p["development"]
        or not p["heldout"]
        or len(set(seeds)) != len(seeds)
        or not all(map(integer, seeds))
        or not p["unseen"]
        or "retain" not in p["families"]
        or len(set(fs)) != len(fs)
        or not set(fs) <= set(FAMILIES)
    ):
        raise ValueError("independent seed and family partitions required")
    names = p["candidates"]
    if (
        len(names) < 2
        or len(set(names)) != len(names)
        or not set(names) <= set(LEVEL)
        or ("M6_PPO" in names and not ppo)
    ):
        raise ValueError("invalid candidates or missing --ppo")
    if not (
        integer(p["samples"])
        and integer(p["seconds"])
        and integer(p["warmup_s"])
        and p["warmup_s"] < p["seconds"]
        and 0 < p["fast_tau"] < 1
        and 0 < p["extra_damping"] < 1
        and 0 < p["min_complete"] <= 1
        and 0 < p["min_retain"] <= 1
    ):
        raise ValueError("invalid timing, sample count or thresholds")
    if base["courses"][-1]["sensor"] == "position":
        raise ValueError("camera course required")
    if smoke:
        p.update(
            samples=1,
            seconds=2,
            warmup_s=1,
            development=p["development"][:1],
            heldout=p["heldout"][:1],
        )
    return c, base


def pack(root):
    temp = root / "batch19_lite.tmp"
    dest = temp.with_suffix(".zip")
    with zipfile.ZipFile(
        temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as z:
        for f in sorted(root.rglob("*")):
            if (
                f.is_file()
                and not f.is_symlink()
                and (
                    f.name
                    in (
                        "manifest.json",
                        "selection.json",
                        "summary.csv",
                        "families.csv",
                        "paired.csv",
                        "confirmation.json",
                    )
                    or f.match("episodes_*.csv")
                )
            ):
                z.write(f, f.relative_to(root))
    temp.replace(dest)
    print(dest)


def run(root, c, base, device, checkpoint, mode, smoke):
    root.mkdir(parents=True, exist_ok=True)
    p = c["campaign"]
    src = Path(__file__).resolve().parents[1]
    lock(
        root / "manifest.json",
        dict(
            config=c,
            base=base,
            torch=str(torch.__version__),
            numpy=np.__version__,
            device=str(device),
            ppo=digest(checkpoint) if checkpoint else None,
            code={str(f.relative_to(src)): digest(f) for f in src.rglob("*.py")},
        ),
    )
    for split in ["development", "heldout"]:
        directory = root / split
        directory.mkdir(exist_ok=True)
        for i, key in enumerate(p[split], 1):
            dest = directory / f"episodes_{key}.csv"
            print(f"{split} {i}/{len(p[split])} seed={key}", flush=True)
            if not dest.exists():
                if mode == "heldout" and split == "development":
                    raise ValueError("complete the development cohort first")
                write(dest, simulate(c, base, split, key, device, checkpoint))
        scores, data = report(directory, p, split)
        if split == "development":
            leader = scores[0]
            chosen = leader["model"]
            lock(
                root / "selection.json",
                dict(
                    smoke=smoke,
                    leader=leader,
                    hashes={
                        str(k): digest(directory / f"episodes_{k}.csv")
                        for k in p[split]
                    },
                ),
            )
            print("Development leader", leader, flush=True)
            if mode == "select":
                break
        else:
            result = next(r for r in scores if r["model"] == chosen)
            paired(directory, p, data, chosen)
            lock(
                root / "confirmation.json",
                dict(
                    smoke=smoke,
                    selected=chosen,
                    passed_gates=bool(
                        not smoke and leader["eligible"] and result["eligible"]
                    ),
                    heldout=result,
                ),
            )
            print("Frozen candidate on heldout", result, flush=True)
    pack(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=["all", "select", "heldout", "pack"], default="all", nargs="?"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--config", default="configs/ablation/b19.yaml")
    parser.add_argument("--out", type=Path, default=Path("runs/b19"))
    parser.add_argument("--ppo", type=Path, help="Optional trained Batch18 M6 last.pt")
    parser.add_argument("--smoke", action="store_true")
    a = parser.parse_args()
    root = a.out / ("smoke" if a.smoke else "full")
    if a.mode == "pack":
        if not (root / "manifest.json").exists():
            parser.error("missing campaign")
        return pack(root)
    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable, set DEVICE=cpu")
    if device.type == "cpu":
        torch.set_num_threads(1)
    if a.smoke:
        print("SMOKE ONLY. Ignore all rankings.")
    c, base = settings(a.config, a.smoke, a.ppo)
    run(root, c, base, device, a.ppo, a.mode, a.smoke)
