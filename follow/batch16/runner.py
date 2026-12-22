"""Batch16 P0 experiment runner. No edits to Batch14/15 or their manifests."""

import argparse, copy, csv, hashlib, json, math, time
from pathlib import Path
from collections import defaultdict
from statistics import mean
import torch
from .agent import ARMS, Actor, Learner
from .eval import episodes, grid, regression
from ..b15_env import course
from ..large import Wide
from ..config import load, validate, integer
from ..evaluate import write
from ..ppo import Policy, save

FROZEN = {
    "B14-F1": "F1/best.pt",
    "B14-F4": "F4/best.pt",
    "B14-R0": "R0/last.pt",
    "B15-plain": "plain/last.pt",
}
SUITES = (
    "primary",
    "screen",
    "scan",
    "drag",
    "scale",
    "B",
    "D",
    "long",
    "history",
    "near",
)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def lock(path, value):
    content = json.dumps(value, sort_keys=True, indent=2)
    if path.exists():
        if path.read_text() != content:
            raise ValueError(
                f"Changed configuration, code or weights: {path}. Select another --out."
            )
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(content)
    tmp.replace(path)


def settings(args):
    c = load(args.config)
    base = load(c.pop("training"))
    validate(base)
    c["short"] = 0
    if args.smoke:
        c.update(envs=8, horizon=8, n=2, every=1, short=10)
        c["ppo"].update(batch=32, epochs=1)
        c["sac"].update(capacity=96, batch=16, interval=4, warmup=16)
        for stage in c["stages"]:
            stage["updates"] = 1
        for k in ("dev_seeds", "test_seeds"):
            c[k] = c[k][:1]
    if args.pilot:
        c.update(envs=64, horizon=100, n=4, every=2, short=300)
        c["ppo"]["batch"] = 2048
        c["sac"].update(capacity=25600, warmup=2048)
        for stage in c["stages"]:
            stage["updates"] = 2
        for k in ("dev_seeds", "test_seeds"):
            c[k] = c[k][:1]
    sets = [c[k] for k in ("train_seeds", "dev_seeds", "test_seeds")]
    flat = sum(sets, [])
    if not all(sets) or len(flat) != len(set(flat)) or not all(map(integer, flat)):
        raise ValueError("independent seed lists required")
    if not all(
        integer(c[k])
        for k in (
            "envs",
            "n",
            "chunk",
            "every",
            "horizon",
            "width",
            "duration",
            "long_duration",
        )
    ):
        raise ValueError("sizes")
    if not c["stages"] or not all(integer(q["updates"]) for q in c["stages"]):
        raise ValueError("stages")
    if (
        not 0 <= c["history_fraction"] < 1
        or not 0 <= c["warmup"] < min(c["duration"], c["long_duration"])
        or not 0 <= c["B"]["warmup"] < c["duration"]
    ):
        raise ValueError("timing or replay")
    q = c["sac"]
    if not 0 < q["interval"] <= c["horizon"] or not c["envs"] <= q["warmup"] <= min(
        q["capacity"], c["envs"] * (c["horizon"] // q["interval"]) * q["interval"]
    ):
        raise ValueError("SAC replay settings")
    for name in SUITES[:-2]:
        keys = [json.dumps(row, sort_keys=True) for row in grid(c, name)]
        if not keys or len(keys) != len(set(keys)):
            raise ValueError(name)
    return c, base


def training_env(c, base, stage, device, key):
    n = c["envs"]
    ids = torch.full((n,), 8, device=device)
    past = round(n * c["history_fraction"])
    ids[:past] = torch.randint(
        8,
        (past,),
        device=device,
        generator=torch.Generator(device=device).manual_seed(key + 103),
    )
    now = course(
        c, base, stage["routes"], stage["depth"], stage["cruise"], 50 * c["duration"]
    )
    return Wide(
        base["courses"][:8] + [now],
        ids,
        device,
        key,
        c["horizon"],
        base["world"],
        windows=True,
    )


def train(root, c, base, tag, seed, device):
    root.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(seed)
    learner = Learner(tag, c, device)
    m = learner.m
    schedule = [
        (i, q) for i, q in enumerate(c["stages"], 1) for _ in range(q["updates"])
    ]
    path = root / "state.pt"

    def val():
        return episodes(
            m,
            c,
            base,
            list(grid(c, "validation")),
            c["dev_seeds"][0],
            device,
            "validation",
            c["short"],
        )

    if path.exists():
        ck = torch.load(path, map_location=device, weights_only=True)
        learner.restore(ck["training"])
        state = ck["state"]
        del ck
    else:
        first = val()
        state = dict(
            log=[],
            best=first,
            initial=first,
            best_step=0,
            best_model=copy.deepcopy(m.state_dict()),
        )
    for i in range(len(state["log"]), len(schedule)):
        stage, q = schedule[i]
        key = seed * 10000 + i
        torch.manual_seed(key)
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        start = time.monotonic()
        metrics = learner.run(training_env(c, base, q, device, key), c["horizon"])
        if not all(math.isfinite(v) for v in metrics.values()):
            raise FloatingPointError(metrics)
        seconds = time.monotonic() - start
        step = i + 1
        score = None
        if (
            step % c["every"] == 0
            or step == len(schedule)
            or stage != schedule[step][0]
        ):
            score = val()
            if score > state["best"]:
                state.update(
                    best=score, best_step=step, best_model=copy.deepcopy(m.state_dict())
                )
        state["log"].append(
            dict(
                step=step,
                stage=stage,
                transitions=step * c["envs"] * c["horizon"],
                actor_params=sum(t.numel() for t in m.parameters()),
                critic_params=sum(
                    t.numel()
                    for t in (
                        learner.v if learner.spec.algo == "ppo" else learner.q
                    ).parameters()
                ),
                replay_size=learner.buf.size if learner.spec.algo == "sac" else 0,
                sample_reuse=(
                    metrics["gradient_steps"]
                    * c["sac"]["batch"]
                    / (c["envs"] * c["horizon"])
                    if learner.spec.algo == "sac"
                    else c["ppo"]["epochs"]
                ),
                train_s=seconds,
                peak_MB=(
                    torch.cuda.max_memory_allocated(device) / 1e6
                    if device.startswith("cuda")
                    else 0
                ),
                validation=score,
                initial=state["initial"],
                best_step=state["best_step"],
                **metrics,
            )
        )
        save(path, dict(training=learner.checkpoint(), state=state))
        write(root / "train.csv", state["log"])
        print(
            f'  {tag} {step}/{len(schedule)} reward={metrics["reward"]:.3f} validation={score} best_step={state["best_step"]}',
            flush=True,
        )
    write(root / "train.csv", state["log"])
    for label, step, weights in [
        ("best", state["best_step"], state["best_model"]),
        ("last", len(schedule), m.state_dict()),
    ]:
        target = root / (label + ".pt")
        if not target.exists():
            save(
                target,
                dict(tag=tag, seed=seed, step=step, model=weights, short=c["short"]),
            )


def read_model(path, tag, seed, c, device, smoke):
    if tag in FROZEN and smoke:
        torch.manual_seed(seed)
        return Policy("feedback").to(device), 0
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if tag in FROZEN:
        model = Policy("feedback")
        if tag.startswith("B14"):
            if ck.get("arm") != tag[4:] or ck.get("seed") != seed or ck.get("smoke"):
                raise ValueError(path)
        else:
            if ck.get("arm") != "plain" or ck["feature"] != "raw":
                raise ValueError(path)
            ck["model"].pop("extra.weight")
    else:
        if (ck["tag"], ck["seed"], ck["short"]) != (tag, seed, c["short"]):
            raise ValueError(path)
        model = Actor(ARMS[tag], c["width"])
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck["step"]


def bench(dest, path, tag, seed, c, base, args, suites):
    m, step = read_model(path, tag, seed, c, args.device, args.smoke)
    dest.mkdir(exist_ok=True, parents=True)
    lock(
        dest / "weights.json",
        dict(
            step=step,
            tag=tag,
            sha="synthetic" if tag in FROZEN and args.smoke else digest(path),
        ),
    )
    for key in c["test_seeds" if args.heldout else "dev_seeds"]:
        for suite in suites:
            variants = (
                list(grid(c, suite)) if suite not in ("history", "near") else [None]
            )
            if args.smoke and len(variants) > 3:
                variants = [variants[0], variants[1], variants[-1]]
            for j in range(0, len(variants), c["chunk"]):
                out = dest / f"{suite}_{key}_{j}.csv"
                trace = (
                    out.with_suffix(".npz")
                    if args.trace and suite not in ("history", "near")
                    else None
                )
                if out.exists() and (trace is None or trace.exists()):
                    continue
                print("  evaluating", out, flush=True)
                if suite in ("history", "near"):
                    results = list(
                        regression(
                            m, c, base, key, args.device, suite, bool(c["short"])
                        )
                    )
                else:
                    results = episodes(
                        m,
                        c,
                        base,
                        variants[j : j + c["chunk"]],
                        key,
                        args.device,
                        suite,
                        c["short"],
                        trace,
                    )
                write(out, [dict(step=step, **r) for r in results])


def read_chunk(rows, file):
    key = file.stem.split("_")[1]
    with file.open() as f:
        for row in csv.DictReader(f):
            idx = (key, row["case"], row["slot"])
            if idx in rows:
                raise ValueError(f"Duplicate {file} {idx}")
            rows[idx] = row


def summarize(root):
    totals = []
    pairs = []
    scenes = []
    factorial = []
    starts = []

    def metrics(rows):
        rows = list(rows)
        cols = "success score complete entered first_good_s first_2s_start longest_s post_entry_score position_only center_only both dead_fraction rmse_m signed_range_m tail_bias_m abs_tail_bias_m tail_slope_mps p95_m speed_mps clip linear residual cancellation saturated action_delta".split()
        res = {"n": len(rows)}
        for col in cols:
            values = [float(r[col]) for r in rows if r.get(col)]
            res[col] = mean(values) if values else None
            if col in ("rmse_m", "tail_bias_m"):
                res["n_" + col] = len(values)
        return res

    for folder in sorted((root / "bench").glob("*/*")):
        split, seed = folder.parent.name, folder.name
        for suite in SUITES:
            arms = defaultdict(dict)
            for file in sorted(folder.glob("*/" + suite + "_*.csv")):
                read_chunk(arms[file.parent.name], file)
            if not arms:
                continue
            external = defaultdict(dict)
            if any(k not in FROZEN for k in arms):
                for f in sorted(folder.parent.glob("*/B1*/" + suite + "_*.csv")):
                    if f.parent.parent != folder and f.parent.name in FROZEN:
                        read_chunk(external[(f.parent.parent.name, f.parent.name)], f)
            controls = {(seed, name): rows for name, rows in arms.items()}
            controls.update(external)
            for label in ("best", "last"):
                names = [t + "-" + label for t in ("M00", "M01", "M10", "M11")]
                if all(
                    name in arms and arms[name].keys() == arms[names[0]].keys()
                    for name in names
                ):
                    for metric in ("score", "success"):
                        a, b, c, d = [
                            100 * mean(float(v[metric]) for v in arms[name].values())
                            for name in names
                        ]
                        factorial.append(
                            dict(
                                split=split,
                                train_seed=seed,
                                suite=suite,
                                checkpoint=label,
                                metric=metric,
                                n=len(arms[names[0]]),
                                sac_current_pp=b - a,
                                sac_sf_pp=d - c,
                                sf_ppo_pp=c - a,
                                sf_sac_pp=d - b,
                                interaction_pp=d - c - b + a,
                            )
                        )
            for name, rows in arms.items():
                meta = dict(
                    split=split,
                    train_seed=seed,
                    suite=suite,
                    model=name,
                    step=next(iter(rows.values()))["step"],
                )
                totals.append(dict(**meta, **metrics(rows.values())))
                bycase = defaultdict(list)
                for r in rows.values():
                    bycase[r["case"]].append(r)
                for case, values in bycase.items():
                    scenes.append(dict(**meta, case=case, **metrics(values)))
                if suite in ("primary", "scan", "screen", "drag"):
                    bystart = defaultdict(list)
                    for case, values in bycase.items():
                        bystart[json.loads(case)["start"]].extend(values)
                    for start, values in bystart.items():
                        starts.append(dict(**meta, start=start, **metrics(values)))
                for (ref_seed, ref), other in controls.items():
                    if name in FROZEN and ref_seed != seed:
                        continue
                    if name == ref:
                        continue
                    if name.split("-")[-1] != ref.split("-")[-1] and not ref.startswith(
                        ("B14", "B15")
                    ):
                        continue
                    if rows.keys() != other.keys():
                        print("Skipping incomplete pair", seed, suite, name, ref)
                        continue
                    diff = [
                        float(r["rmse_m"]) - float(other[k]["rmse_m"])
                        for k, r in rows.items()
                        if r["rmse_m"] and other[k]["rmse_m"]
                    ]
                    pairs.append(
                        dict(
                            **meta,
                            baseline=ref,
                            baseline_train_seed=ref_seed,
                            n=len(rows),
                            n_rmse=len(diff),
                            delta_rmse_m=mean(diff) if diff else None,
                            **{
                                "delta_"
                                + k
                                + "_pp": 100
                                * mean(
                                    float(r[k]) - float(other[idx][k])
                                    for idx, r in rows.items()
                                )
                                for k in ("score", "success")
                            },
                        )
                    )
    for name, rows in [
        ("overall", totals),
        ("scenes", scenes),
        ("paired", pairs),
        ("factorial", factorial),
        ("starts", starts),
    ]:
        if rows:
            write(root / (name + ".csv"), rows)
    print(f"{root}: {len(totals)} summaries, {len(pairs)} pairs")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode",
        choices=["plan", "diagnose", "train", "eval", "all", "compare"],
        default="plan",
        nargs="?",
    )
    p.add_argument("--config", default="configs/ablation/b16.yaml")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, default=Path("runs/b16"))
    p.add_argument("--arms", nargs="+", choices=list(ARMS) + ["K0"])
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--baseline-seeds", nargs="+", type=int, default=[901, 902, 903])
    p.add_argument("--frozen", nargs="+", choices=list(FROZEN), default=list(FROZEN))
    p.add_argument("--b14", type=Path, default=Path("runs/b14"))
    p.add_argument("--b15", type=Path, default=Path("runs/b15"))
    p.add_argument("--suites", nargs="+", choices=SUITES)
    p.add_argument(
        "--checkpoints", nargs="+", choices=["best", "last"], default=["best", "last"]
    )
    p.add_argument("--trace", action="store_true")
    p.add_argument("--heldout", action="store_true")
    options = p.add_mutually_exclusive_group()
    options.add_argument("--smoke", action="store_true")
    options.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    root = args.out / ("smoke" if args.smoke else "pilot" if args.pilot else "full")
    if args.mode == "compare":
        return summarize(root)
    c, base = settings(args)
    arms = list(dict.fromkeys("H0" if a == "K0" else a for a in (args.arms or ARMS)))
    seeds = args.seeds or c["train_seeds"]
    if (
        not all(integer(v) for v in seeds)
        or len(set(seeds)) != len(seeds)
        or set(seeds) & set(c["test_seeds"] + c["dev_seeds"])
    ):
        p.error("overlapping seeds")
    steps = sum(q["updates"] for q in c["stages"]) * c["envs"] * c["horizon"]
    print(
        "Batch16",
        root,
        "seeds",
        seeds,
        "steps/arm",
        steps,
        "total",
        len(arms) * len(seeds) * steps,
    )
    for tag in arms:
        print(tag, ARMS[tag])
    if args.mode == "plan":
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA unavailable. Use DEVICE=cpu for smoke tests.")
    if args.device == "cpu":
        torch.set_num_threads(1)
    root.mkdir(parents=True, exist_ok=True)
    lock(
        root / "manifest.json",
        dict(
            config=c,
            base=base,
            device=args.device,
            code={
                str(p.relative_to(Path(__file__).parents[1])): digest(p)
                for d in (Path(__file__).parent, Path(__file__).parents[1])
                for p in d.glob("*.py")
            },
        ),
    )
    split = "heldout" if args.heldout else "dev"
    if args.mode == "diagnose":
        suites = args.suites or ["scan", "drag", "primary"]
        jobs = []
        for seed in args.baseline_seeds:
            for tag in args.frozen:
                folder = (
                    args.b14 / f"seed_{seed}"
                    if tag.startswith("B14")
                    else args.b15 / "train" / str(seed)
                )
                source = folder / FROZEN[tag]
                if not args.smoke and not source.is_file():
                    raise FileNotFoundError(source)
                jobs.append(
                    (root / "bench" / split / str(seed) / tag, source, tag, seed)
                )
        for i, job in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] frozen {job[2]} {job[3]}", flush=True)
            bench(*job, c, base, args, suites)
    else:
        jobs = [(seed, tag) for seed in seeds for tag in arms]
        for i, (seed, tag) in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] {seed} {tag}", flush=True)
            folder = root / "train" / str(seed) / tag
            if args.mode in ("train", "all"):
                train(folder, c, base, tag, seed, args.device)
            if args.mode in ("eval", "all"):
                for label in args.checkpoints:
                    bench(
                        root / "bench" / split / str(seed) / (tag + "-" + label),
                        folder / (label + ".pt"),
                        tag,
                        seed,
                        c,
                        base,
                        args,
                        args.suites or ["primary", "screen"],
                    )
    if args.mode != "train":
        summarize(root)


if __name__ == "__main__":
    main()
