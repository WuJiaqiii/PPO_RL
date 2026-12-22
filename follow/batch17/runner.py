"""Batch17 controller diagnostics, ablations and paired evaluation."""

import argparse, copy, math, time
from pathlib import Path
import torch
from ..batch16 import runner as b16
from ..config import integer
from ..evaluate import write
from ..ppo import save
from ..large import Wide
from .agent import ALIASES, ARMS, GROUPS, Actor, Learner, select
from .eval import SUITES, cases, episodes, summarize


def configure(args):
    c, base = b16.settings(args)
    z = c["ablation"]
    r = c["ramp"]
    if not (
        r["initial"] > 0
        and len(set(r["final"])) == len(r["final"]) > 0
        and min(r["final"]) > r["initial"]
        and r["duration_s"] > 0
        and 0 < r["start_s"] < c["duration"] - r["duration_s"] - 1
    ):
        raise ValueError("ramp timing or speed")
    if (
        not integer(c["selection_seconds"])
        or not 0 <= c["selection_warmup"] < c["selection_seconds"]
    ):
        raise ValueError("selection timing")
    if (
        not integer(c["selection_seed"])
        or c["selection_seed"] in c["dev_seeds"] + c["test_seeds"]
    ):
        raise ValueError("selection seed")
    if (
        not all(
            integer(v)
            for v in z["intro"] + z["wide"] + [z["actor_delay"], z["extra_epochs"]]
        )
        or len(z["intro"]) != 8
        or len(z["wide"]) != len(c["stages"])
    ):
        raise ValueError("C4 budget or update settings")
    if not c["short"] and sum(z["intro"] + z["wide"]) != sum(
        r["updates"] for r in c["stages"]
    ):
        raise ValueError("C4 budget must match")
    if not (
        0 < z["rollback_min_factor"] <= z["rollback_lr_factor"] < 1
        and 0 <= z["score_drop"] <= 1
        and 0 <= z["completion_drop"] <= 1
    ):
        raise ValueError("rollback thresholds")
    if not all(
        math.isfinite(v) and v > 0
        for v in [*c["control"].values(), *c["reward"].values(), z["actor_lr_factor"]]
    ):
        raise ValueError("control, reward or learning rate")
    return c, base


def stages(c, tag):
    wide = [q["updates"] for q in c["stages"]]
    intro = []
    if tag == "C4":
        p = c["ablation"]
        intro, wide = p["intro"], p["wide"]
        if c["short"]:
            # Smoke and pilot sample representative early courses within the same budget.
            return [0, 7, 10] if c["short"] == 10 else [0, 3, 7, 8, 9, 10]
    return [i for i, n in enumerate(intro) for _ in range(n)] + [
        i + 8 for i, n in enumerate(wide) for _ in range(n)
    ]


def environment(c, base, i, device, key):
    if i >= 8:
        return b16.training_env(c, base, c["stages"][i - 8], device, key)
    ids = torch.full((c["envs"],), i, device=device)
    n = round(c["history_fraction"] * c["envs"]) if i else 0
    if n:
        ids[:n] = torch.randint(
            i,
            (n,),
            generator=torch.Generator(device=device).manual_seed(key + 103),
            device=device,
        )
    return Wide(base["courses"][:8], ids, device, key, c["horizon"], base["world"])


def rank(r):
    return (r["complete"], r["score"], -r["error"])


def protect(learner, state, r):
    p = learner.c["ablation"]
    best = state["best"]
    if (
        r["complete"] >= best["complete"] - p["completion_drop"]
        and r["score"] >= best["score"] - p["score_drop"]
    ):
        return False
    state["rollbacks"] += 1
    # deep copy prevents subsequent optimizer / replay writes from mutating the anchor
    learner.restore(copy.deepcopy(state["anchor"]))
    factor = max(
        p["rollback_min_factor"], p["rollback_lr_factor"] ** state["rollbacks"]
    )
    for group in learner.opts["actor"].param_groups:
        group["lr"] = learner.cfg["actor_lr"] * factor
    return True


def train(folder, tag, seed, c, base, device):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "state.pt"
    schedule = stages(c, tag)
    torch.manual_seed(seed)
    learner = Learner(tag, c, device)
    m = learner.m
    guard = tag == "C6"

    def validate():
        return episodes(
            m,
            c,
            base,
            cases(c, "validation"),
            c["selection_seed"],
            device,
            "validation",
        )

    if path.exists():
        ck = torch.load(path, map_location=device, weights_only=True)
        if (ck["tag"], ck["seed"]) != (tag, seed):
            raise ValueError(path)
        learner.restore(ck["learner"])
        state = ck["state"]
        del ck
    else:
        first = validate()
        state = dict(
            log=[],
            best=first,
            initial=first,
            best_step=0,
            best_model=copy.deepcopy(m.state_dict()),
            rollbacks=0,
        )
        if guard:
            state["anchor"] = copy.deepcopy(learner.checkpoint())
    for idx in range(len(state["log"]), len(schedule)):
        start = time.monotonic()
        phase = schedule[idx]
        step = idx + 1
        key = seed * 10000 + idx
        torch.manual_seed(key)
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        lr = learner.opts["actor"].param_groups[0]["lr"]
        metrics = learner.run(environment(c, base, phase, device, key), c["horizon"])
        if not all(math.isfinite(v) for v in metrics.values()):
            raise FloatingPointError(metrics)
        elapsed = time.monotonic() - start
        val = None
        rollback = False
        if step % c["every"] == 0 or step == len(schedule) or schedule[step] != phase:
            val = validate()
            if rank(val) > rank(state["best"]):
                state.update(
                    best_step=step, best=val, best_model=copy.deepcopy(m.state_dict())
                )
                if guard:
                    state["anchor"] = copy.deepcopy(learner.checkpoint())
            elif guard:
                rollback = protect(learner, state, val)
        record = dict(
            step=step,
            phase=f"C{phase+1:02d}" if phase < 8 else f"W{phase-7}",
            transitions=step * c["envs"] * c["horizon"],
            train_s=elapsed,
            actor_params=sum(p.numel() for p in m.parameters() if p.requires_grad),
            replay_size=learner.buf.size if learner.arm.algo == "sac" else 0,
            actor_lr=lr,
            peak_MB=(
                torch.cuda.max_memory_allocated(device) / 1e6
                if device.startswith("cuda")
                else 0
            ),
            rollback=rollback,
            rollbacks=state["rollbacks"],
            best_step=state["best_step"],
            **metrics,
        )
        for name in ("complete", "score", "error"):
            record["initial_" + name] = state["initial"][name]
            record["val_" + name] = val[name] if val else None
        state["log"].append(record)
        save(path, dict(tag=tag, seed=seed, state=state, learner=learner.checkpoint()))
        write(folder / "train.csv", state["log"])
        print(
            f"  {tag} {step}/{len(schedule)} {record['phase']} reward={metrics['reward']:.3f} failures={metrics['failures']} validation={val} best={state['best_step']} rollback={rollback}",
            flush=True,
        )
    write(folder / "train.csv", state["log"])
    for name, step, weights in [
        ("best", state["best_step"], state["best_model"]),
        ("last", len(schedule), m.state_dict()),
    ]:
        file = folder / (name + ".pt")
        if not file.exists():
            save(
                file,
                dict(tag=tag, seed=seed, step=step, short=c["short"], model=weights),
            )


def evaluate(root, model, name, seed, step, sha, c, base, args):
    folder = root / "bench" / ("heldout" if args.heldout else "dev") / str(seed) / name
    folder.mkdir(parents=True, exist_ok=True)
    b16.lock(folder / "weights.json", dict(name=name, step=step, sha=sha))
    for key in c["test_seeds" if args.heldout else "dev_seeds"]:
        for suite in args.suites:
            rows = cases(c, suite)
            if args.smoke and len(rows) > 3:
                rows = [rows[0], rows[1], rows[-1]]
            for j in range(0, len(rows), c["chunk"]):
                file = folder / f"{suite}_{key}_{j}.csv"
                trace = file.with_suffix(".npz") if args.trace else None
                if file.exists() and (trace is None or trace.exists()):
                    continue
                print("  evaluating", file, flush=True)
                data = episodes(
                    model.eval(),
                    c,
                    base,
                    rows[j : j + c["chunk"]],
                    key,
                    args.device,
                    suite,
                    trace,
                )
                write(file, [dict(step=step, **r) for r in data])


def frozen(root, c, base, args):
    for name in args.frozen:
        if name == "B16-M01":
            path = args.b16 / "train" / str(args.seed16) / "M01" / "best.pt"
            m, step = b16.read_model(
                path, "M01", args.seed16, dict(c, short=0), args.device, False
            )
            seed = args.seed16
        else:
            path = args.b14 / f"seed_{args.seed14}" / b16.FROZEN[name]
            m, step = b16.read_model(path, name, args.seed14, c, args.device, False)
            seed = args.seed14
        evaluate(
            root, m, f"{name}-{seed}", "frozen", step, b16.digest(path), c, base, args
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode",
        choices=["plan", "control", "train", "eval", "all", "frozen", "compare"],
        nargs="?",
        default="plan",
    )
    p.add_argument("--config", default="configs/ablation/b17.yaml")
    p.add_argument("--out", type=Path, default=Path("runs/b17"))
    p.add_argument("--device", default="cuda")
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--groups", nargs="+", choices=list(GROUPS))
    choice.add_argument("--arms", nargs="+", choices=list(ARMS) + list(ALIASES))
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--suites", nargs="+", choices=SUITES, default=["primary"])
    p.add_argument(
        "--checkpoints", nargs="+", choices=["best", "last"], default=["best", "last"]
    )
    p.add_argument("--trace", action="store_true")
    p.add_argument("--heldout", action="store_true")
    p.add_argument("--b14", type=Path, default=Path("runs/b14"))
    p.add_argument("--b16", type=Path, default=Path("runs/b16/full"))
    p.add_argument("--seed14", type=int, default=901)
    p.add_argument("--seed16", type=int, default=1601)
    p.add_argument(
        "--frozen",
        nargs="+",
        choices=["B14-F1", "B14-F4", "B16-M01"],
        default=["B14-F4"],
    )
    short = p.add_mutually_exclusive_group()
    short.add_argument("--pilot", action="store_true")
    short.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    root = args.out / ("smoke" if args.smoke else "pilot" if args.pilot else "full")
    if args.mode == "compare":
        return summarize(root)
    c, base = configure(args)
    tags = select(args.arms, args.groups or (["A"] if args.mode == "control" else None))
    seeds = args.seeds or c["train_seeds"]
    if (
        not all(integer(v) for v in seeds)
        or len(set(seeds)) != len(seeds)
        or set(seeds) & set(c["test_seeds"] + c["dev_seeds"] + [c["selection_seed"]])
    ):
        p.error("invalid or overlapping seeds")
    if args.mode == "control" and set(tags) - set(GROUPS["A"]):
        p.error("control supports A0..A7")
    if args.mode == "frozen" and (args.arms or args.groups):
        p.error("use --frozen for legacy weights")
    if args.mode == "plan":
        for t in tags:
            print(t, ARMS[t])
        print("Aliases", ALIASES)
        print(
            len(tags),
            "arms, total training transitions:",
            sum(len(stages(c, t)) for t in tags)
            * len(seeds)
            * c["envs"]
            * c["horizon"],
        )
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA unavailable. Use DEVICE=cpu for checks.")
    if args.device == "cpu":
        torch.set_num_threads(1)
    root.mkdir(exist_ok=True, parents=True)
    src = Path(__file__).resolve().parents[1]
    b16.lock(
        root / "manifest.json",
        dict(
            config=c,
            base=base,
            device=args.device,
            arms={k: vars(v) for k, v in ARMS.items()},
            code={
                str(file.relative_to(src)): b16.digest(file)
                for d in [src, src / "batch16", src / "batch17"]
                for file in d.glob("*.py")
            },
        ),
    )
    if args.mode == "frozen":
        frozen(root, c, base, args)
    else:
        jobs = [
            (seed, t)
            for seed in ([0] if args.mode == "control" else seeds)
            for t in tags
        ]
        for i, (seed, t) in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] {args.mode} {seed} {t}", flush=True)
            if args.mode == "control":
                torch.manual_seed(0)
                evaluate(
                    root,
                    Actor(ARMS[t], c).to(args.device),
                    t + "-init",
                    "control",
                    0,
                    "initial",
                    c,
                    base,
                    args,
                )
                continue
            folder = root / "train" / str(seed) / t
            if args.mode in ("train", "all"):
                train(folder, t, seed, c, base, args.device)
            if args.mode in ("eval", "all"):
                for label in args.checkpoints:
                    path = folder / (label + ".pt")
                    ck = torch.load(path, map_location="cpu", weights_only=True)
                    if (ck["tag"], ck["seed"], ck["short"]) != (t, seed, c["short"]):
                        raise ValueError(path)
                    m = Actor(ARMS[t], c)
                    m.load_state_dict(ck["model"])
                    evaluate(
                        root,
                        m.to(args.device),
                        t + "-" + label,
                        seed,
                        ck["step"],
                        b16.digest(path),
                        c,
                        base,
                        args,
                    )
    if args.mode != "train":
        summarize(root)
