"""Batch21 long-range filming, resumable train/eval and paired reports."""

import argparse, csv, zipfile
from itertools import product
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
import torch
import numpy as np
import yaml
from .motion import FAMILIES
from .io import digest, lock, write
from .scene import conditions
from .evaluate import evaluate
from .train import train, models, plan


class Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        obj = super().construct_mapping(node, deep)
        if len(obj) != len(node.value) or any(type(k) != str for k in obj):
            raise ValueError("Duplicate or non-string YAML key")
        return obj


def integer(x):
    return type(x) == int and x > 0


def settings(config, smoke=False):
    c = yaml.load(Path(config).read_text(encoding="utf-8"), Loader=Loader)
    a = c["control"]
    families = c["campaign"]["families"] + c["campaign"]["unseen"]
    if not (
        c["campaign"]["families"]
        and len(set(families)) == len(families)
        and set(families) <= set(FAMILIES)
    ):
        raise ValueError("unique known motion families required")
    max_tilt = 80 if c.get("task") == "capture" else 30
    if not (
        0 < a["reference_mps"] < c["world"]["speed_limit"]
        and 0 < a["tilt_ref_deg"] <= a["loaded_ref_deg"] <= a["loaded_deg"] < max_tilt
        and all(len(x) == 2 and 0 <= x[0] < x[1] for x in (a["fade_m"], a["drag_band"]))
        and len(a["residual_bound"]) == 4
        and all(v > 0 for v in a["residual_bound"])
        and all(a[k] > 0 for k in (
            "filter_tau", "accel_tau", "accel_limit", "disturbance_tau",
            "difference_cap", "estimate_slew_mps2"
        ))
    ):
        raise ValueError("invalid F7-start controller parameters")
    if c.get("task") == "capture":
        cap = c.get("capture", {})
        if not (
            0 < float(cap.get("radius_m", 0)) <= 5
            and c.get("motion_profile") in ("highspeed", "fixedwing")
            and c.get("airframe")
        ):
            raise ValueError("capture task requires a radius, high-speed motion profile and airframe")
    if not all(integer(v) for v in (c["width"], c["ppo"]["epochs"], c["ppo"]["batch"])):
        raise ValueError("invalid PPO dimensions")
    p = c["long_range"]
    fit = p["fit"]
    world = c["world"]
    cam = world["camera"]
    if not fit["stages"] or not all(
        integer(i)
        for i in [
            p["samples"],
            p["acquire_s"],
            p["confirm_s"],
            p["progress_s"],
            p["fixed_s"],
            p["warmup_s"],
            p["shift_s"],
            *p["windows_s"],
            fit["chunk_s"],
            fit["chunks"],
            fit["samples"],
            fit["validation_samples"],
            fit["seed"],
            *[s["rounds"] for s in fit["stages"]],
        ]
    ):
        raise ValueError("positive sample counts and durations required")
    if (
        not p["windows_s"]
        or sorted(set(p["windows_s"])) != p["windows_s"]
        or not p["warmup_s"] < p["fixed_s"] <= p["windows_s"][0]
        or not p["confirm_s"] <= p["acquire_s"]
        or p["acquire_s"] + p["windows_s"][-1] > 540
        or p["shift_s"] > p["windows_s"][0] // 2
        or fit["chunks"] * fit["chunk_s"] > 540
    ):
        raise ValueError("invalid acquisition, hold or shift timing")
    seeds = (
        p["seeds"]
        + [fit["validation_seed"]]
        + [fit["seed"] * 10000 + i + 1 for i in range(len(plan(fit)))]
    )
    if (
        not p["seeds"]
        or len(seeds) != len(set(seeds))
        or not all(map(integer, seeds))
    ):
        raise ValueError("independent train/selection/test seeds required")
    if not (
        0 < p["ideal_min_px"] <= cam["min_px"]
        and world["max_error"] <= p["ideal_max_error"] <= 500
    ):
        raise ValueError("invalid ideal envelope")
    for profile, depths in [
        ("native", p["native"]),
        ("ideal", p["ideal"]),
        ("ideal", fit["validation_depths"]),
    ] + [("ideal", s["depths"]) for s in fit["stages"]]:
        pixels = cam["min_px"] if profile == "native" else p["ideal_min_px"]
        error = world["max_error"] if profile == "native" else p["ideal_max_error"]
        maximum = min(
            260.0, error + c["gap"], cam["focal_px"] * cam["target_m"] / pixels
        )
        if (
            not depths
            or len(set(depths)) != len(depths)
            or any(not 5 <= d <= maximum for d in depths)
        ):
            raise ValueError(
                f"{profile} depths must be distinct and within [5,{maximum:g}] m"
            )
    if smoke:
        p.update(
            samples=1,
            acquire_s=2,
            confirm_s=1,
            windows_s=[2, 3],
            fixed_s=2,
            warmup_s=1,
            shift_s=1,
            progress_s=1,
            seeds=p["seeds"][:1],
        )
        fit.update(samples=1, validation_samples=1, chunk_s=1, chunks=2)
        for stage in fit["stages"]:
            stage["rounds"] = 1
        c["ppo"].update(batch=512, epochs=1)
    return c


def report(folder, c, names):
    p = c["long_range"]
    families = c["campaign"]["families"] + c["campaign"]["unseen"]
    expected = set(
        product(
            names, conditions(p), families, range(p["samples"]), ("rest", "matched")
        )
    )
    groups = defaultdict(list)
    refs = {}
    for seed in p["seeds"]:
        with (folder / f"episodes_{seed}.csv").open() as f:
            rows = list(csv.DictReader(f))
        observed = {
            (
                r["model"],
                (r["profile"], float(r["depth"])),
                r["family"],
                int(r["slot"]),
                r["start"],
            )
            for r in rows
        }
        if (
            len(rows) != len(expected)
            or observed != expected
            or any(int(r["seed"]) != seed for r in rows)
        ):
            raise ValueError(f"unpaired or incomplete evaluation: {seed}")
        for r in rows:
            r["key"] = tuple(
                r[k] for k in ("seed", "profile", "depth", "family", "slot", "start")
            )
            if r["model"] == "F7-start":
                refs[r["key"]] = r
            for family, start in [("all", "all"), (r["family"], r["start"])]:
                groups[r["model"], r["profile"], r["depth"], family, start].append(r)
    summary, details = [], []
    for (name, profile, depth, family, start), rows in groups.items():

        def avg(k):
            values = [float(r[k]) for r in rows if r[k] != ""]
            return mean(values) if values else ""

        times = [float(r["acquired_s"]) for r in rows if r["acquired_s"]]
        row = dict(
            model=name,
            profile=profile,
            depth=depth,
            family=family,
            start=start,
            n=len(rows),
            fixed_success=avg("fixed_success"),
            acquired=avg("acquired"),
            median_acquired_s=median(times) if times else "",
            timeout=sum(r["failure"] == "timeout" for r in rows),
            speed_fail=sum(r["failure"] == "speed" for r in rows),
            tilt_fail=sum(r["failure"] == "tilt" for r in rows),
            visibility_fail=sum(r["failure"] == "visibility" for r in rows),
            max_speed=max(float(r["peak_speed"]) for r in rows),
            max_tilt=max(float(r["peak_tilt"]) for r in rows),
        )
        for w in p["windows_s"]:
            for k in (
                "success",
                "complete",
                "score",
                "rmse",
                "longest_bad_s",
                "recoveries",
            ):
                field = f"{k}_{w}"
                row[field] = avg(field)
            k = f"success_{w}"
            diffs = [float(r[k]) - float(refs[r["key"]][k]) for r in rows]
            row[f"wins_{w}"] = diffs.count(1)
            row[f"losses_{w}"] = diffs.count(-1)
        (summary if family == "all" else details).append(row)
    write(folder / "summary.csv", summary)
    write(folder / "families.csv", details)


def pack(root, batch="batch21"):
    path = root / (batch + "_lite.zip")
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(root.rglob("*")):
            if (
                f.is_file()
                and not f.is_symlink()
                and (
                    f.name
                    in {
                        "manifest.json",
                        "selection.csv",
                        "training.csv",
                        "summary.csv",
                        "families.csv",
                        "paired_backends.csv",
                    }
                    or f.match("episodes_*.csv")
                )
            ):
                z.write(f, f.relative_to(root))
    tmp.replace(path)
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=["transfer", "baseline", "train", "eval", "all", "pack"],
        default="baseline",
        nargs="?",
    )
    parser.add_argument("--config", default="configs/follow.yaml")
    parser.add_argument("--out", type=Path, default=Path("runs/follow"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--backend", choices=["torch", "airlib"], default="torch")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--wind-mps", type=float, default=4.0)
    parser.add_argument("--source", type=Path, default=Path("../code/runs/b21/full/training"))
    parser.add_argument("--batch22", action="store_true")
    a = parser.parse_args()
    batch = "batch22" if a.batch22 or a.backend == "airlib" or a.pilot or a.mode == "transfer" else "batch21"
    root = a.out / ("smoke" if a.smoke else "pilot" if a.pilot else "full")
    if a.mode == "pack":
        if not (root / "manifest.json").exists():
            parser.error("missing run")
        return pack(root, batch)
    c = settings(a.config, a.smoke)
    if c.get("task") == "capture":
        parser.error("capture task is run with: python batch28.py ...")
    p = c["long_range"]
    if a.pilot or (a.smoke and batch == "batch22"):
        p.update(samples=1, seeds=p["seeds"][:1], native=[60], ideal=[250])
        fit = p["fit"]
        fit.update(samples=1, validation_samples=1, validation_depths=[60],
                   stages=[dict(rounds=1, depths=[10, 60])])
        if not a.smoke:
            p.update(acquire_s=150, windows_s=[30], fixed_s=30, warmup_s=5, shift_s=15)
            fit.update(chunks=2, chunk_s=10)
    device = torch.device(a.device)
    if a.backend == "airlib":
        if device.type != "cpu" or not 0 <= a.wind_mps <= 30:
            parser.error("AirLib requires --device cpu and wind scale in [0,30]")
        c.update(backend="airlib", wind_mps=a.wind_mps)
    if device.type == "cpu":
        torch.set_num_threads(1)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use DEVICE=cpu")
    if a.smoke:
        print("SMOKE ONLY. Ignore metrics.")
    root.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).resolve().parents[1]
    code = {
        str(f.relative_to(src)): digest(f)
        for f in (src / "follow").rglob("*.py")
    }
    if a.backend == "airlib":
        from .airlib import LIB
        for file in (LIB, src / "native/airlib.cpp", src / "build_airlib.sh"):
            code[str(file.relative_to(src))] = digest(file)
    lock(
        root / "manifest.json",
        dict(
            config=c,
            device=str(device),
            torch=str(torch.__version__),
            numpy=np.__version__,
            code=code,
        ),
    )
    folder = root / "training"
    if a.mode in ("train", "all"):
        train(folder, c, device)
    if a.mode != "train":
        fixed = a.mode == "baseline"
        if a.mode == "transfer":
            from .ppo import Residual
            policies, steps, sha = {"F7-start": None}, {}, {}
            for tag in ("best", "last"):
                file = a.source / (tag + ".pt")
                sha[tag] = digest(file)
                ck = torch.load(file, weights_only=True, map_location=device)
                net = Residual(c).to(device)
                net.load_state_dict(ck["model"])
                policies[tag] = net.eval()
                steps[tag] = ck["step"]
            print("Transferred updates", steps)
            output = root / "transfer"
        else:
            policies, steps = models(folder, c, device, fixed)
            sha = None if fixed else digest(folder / "state.pt")
            output = root / ("baseline" if fixed else "eval")
        output.mkdir(exist_ok=True)
        lock(
            output / "manifest.json",
            dict(
                models=list(policies),
                steps=steps,
                sha=sha,
            ),
        )
        seeds = c["long_range"]["seeds"]
        for i, seed in enumerate(seeds, 1):
            path = output / f"episodes_{seed}.csv"
            print(f"{i}/{len(seeds)} seed={seed} models={list(policies)}", flush=True)
            if not path.exists():
                write(path, evaluate(c, policies, seed, device))
        report(output, c, policies)
    pack(root, batch)
