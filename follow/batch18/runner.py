"""Experiment entry point, resumable PPO and compact, paired evaluation."""

import argparse
import copy
import math
from pathlib import Path
import random
import zipfile
import torch

from ..batch16 import agent as b16
from ..batch16.runner import digest, lock
from ..batch17.runner import configure
from ..config import integer
from ..evaluate import write
from ..ppo import save
from .control import ARMS, Residual, Stream
from .scene import cases, Motion, CUSTOM
from .eval import evaluate, quality, summarize


def settings(args):
    c, base = configure(args)
    p = c["motion"]
    if args.seeds:
        c["train_seeds"] = args.seeds
    seeds = sum([c[k] for k in ("dev_seeds", "test_seeds", "train_seeds")], []) + [
        c["selection_seed"]
    ]
    if not all(map(integer, seeds)) or len(set(seeds)) != len(seeds):
        raise ValueError("seed overlap or invalid seed")
    if not (
        0 < p["tilt_ref_deg"] <= p["loaded_ref_deg"] < 30
        and len(p["residual_bound"]) == 4
        and all(
            math.isfinite(v) and v > 0
            for v in [
                *p["residual_bound"],
                p["accel_limit"],
                p["accel_tau"],
                p["disturbance_tau"],
            ]
        )
    ):
        raise ValueError("invalid motion settings")
    if not p["stages"] or c["envs"] % 8:
        raise ValueError("need stages and envs divisible by eight")
    if args.pilot:
        # Long enough to see several turns, but keep the smoke run tiny.
        c["short"] = 1000
        c["horizon"] = 300
    for stage in p["stages"]:
        if (
            not integer(stage["updates"])
            or not stage["suites"]
            or "stress" in stage["suites"]
        ):
            raise ValueError("invalid schedule or stress used in training")
        if len(cases(c, stage["suites"])) < 8:
            raise ValueError("each stage needs at least four route settings")
        if c["short"]:
            stage["updates"] = 1 if args.smoke else 2
    for suite, data in p["suites"].items():
        if not data or len(set(map(tuple, data))) != len(data):
            raise ValueError(suite)
        for r, v, d, z in data:
            if r not in (*CUSTOM, "line", "tour", "circle") or not (
                0 < v <= 6 and 0 <= d <= 0.3 and 2 < z <= 100
            ):
                raise ValueError((suite, r, v, d, z))
    if not (
        0 <= c["selection_warmup"] < c["selection_seconds"]
        and isinstance(c["selection_warmup"], int)
        and isinstance(c["warmup"], int)
    ):
        raise ValueError("invalid warm-up")
    if base["courses"][-1]["sensor"] == "position":
        raise ValueError("filming requires a camera course")
    return c, base


class Learner(b16.Learner):
    def __init__(self, c, device):
        self.spec = b16.Spec("ppo", False, False, "s")
        self.cfg = c["ppo"]
        self.m = Residual(c).to(device)
        self.v = b16.net(b16.DIMS["s"], c["width"], 1).to(device)
        self.models = {"actor": self.m, "value": self.v}
        self.opts = {
            "actor": torch.optim.Adam(self.m.parameters(), lr=self.cfg["actor_lr"]),
            "value": torch.optim.Adam(self.v.parameters(), lr=self.cfg["critic_lr"]),
        }


def rank(q):
    return (q["complete"], q["success"], q["score"], -q["penalized_mae"])


def train(folder, c, base, arm, seed, device):
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    learner = Learner(c, device)
    path = folder / "state.pt"
    val = cases(c, ["retain", "fast", "turns", "surge", "drag", "approach"])

    def validate(step):
        q = quality(
            evaluate(
                c, base, val, {arm: (arm, learner.m)}, c["selection_seed"], device, True
            )
        )
        return dict(step=step, **q)

    if path.exists():
        ck = torch.load(path, map_location=device, weights_only=True)
        learner.restore(ck["learner"])
        state = ck["state"]
    else:
        initial = validate(0)
        state = dict(
            log=[],
            selection=[initial],
            best=initial,
            weights=copy.deepcopy(learner.m.state_dict()),
        )
    plan = [
        (i, s)
        for i, s in enumerate(c["motion"]["stages"], 1)
        for _ in range(s["updates"])
    ]
    for idx in range(len(state["log"]), len(plan)):
        step = idx + 1
        stage, params = plan[idx]
        key = seed * 10000 + step
        torch.manual_seed(key)
        # Four sampled route settings, each paired across both starts and arms.
        pool = cases(c, params["suites"])
        picks = random.Random(key).sample(pool[::2], 4)
        rows = [dict(r, start=start) for r in picks for start in ("rest", "matched")]
        e = Motion(c, base, rows, c["envs"] // 8, key, device, c["horizon"])
        s = Stream(e, c, torch.full_like(e.ids, ARMS.index(arm)))
        stats = learner.ppo(s, c["horizon"])
        if not all(math.isfinite(x) for x in stats.values()):
            raise FloatingPointError(stats)
        state["log"].append(dict(step=step, stage=stage, key=key, **stats))
        if step % c["every"] == 0 or step == len(plan):
            q = validate(step)
            state["selection"].append(q)
            if rank(q) > rank(state["best"]):
                state.update(best=q, weights=copy.deepcopy(learner.m.state_dict()))
        save(path, dict(learner=learner.checkpoint(), state=state))
        print(
            f'{arm}/{seed} PPO {step}/{len(plan)}  reward={stats["reward"]:.3f}  best={state["best"]["step"]}',
            flush=True,
        )
    write(folder / "training.csv", state["log"])
    write(folder / "selection.csv", state["selection"])
    for label, step, weights in [
        ("best", state["best"]["step"], state["weights"]),
        ("last", len(plan), learner.m.state_dict()),
    ]:
        save(folder / (label + ".pt"), dict(arm=arm, step=step, model=weights))


def package(root):
    path = root / "batch18_lite.zip"
    temp = path.with_suffix(".tmp")
    with zipfile.ZipFile(
        temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as z:
        for f in sorted(root.rglob("*")):
            if (
                f.is_file()
                and not f.is_symlink()
                and (
                    f.name
                    in {
                        "manifest.json",
                        "summary.csv",
                        "paired.csv",
                        "selection.csv",
                        "training.csv",
                        "checkpoints.csv",
                    }
                    or f.match("episodes_*.csv")
                )
            ):
                z.write(f, f.relative_to(root))
    temp.replace(path)
    print(f"Upload {path} ({path.stat().st_size/1024:.1f} KiB)")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["bench", "train", "eval", "all", "pack"])
    p.add_argument("--config", default="configs/ablation/b18.yaml")
    p.add_argument("--out", type=Path, default=Path("runs/b18"))
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--arms", nargs="+", choices=ARMS, default=["A7", "M6"], help="PPO backbones"
    )
    p.add_argument("--suites", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--heldout", action="store_true")
    q = p.add_mutually_exclusive_group()
    q.add_argument("--smoke", action="store_true")
    q.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    root = a.out / ("smoke" if a.smoke else "pilot" if a.pilot else "full")
    if a.mode == "pack":
        if not (root / "manifest.json").is_file():
            p.error("missing manifest")
        return package(root)
    if a.heldout and a.mode not in ("eval", "bench"):
        p.error("use --heldout after training")
    c, base = settings(a)
    suites = a.suites or list(c["motion"]["suites"])
    if (
        not set(suites) <= set(c["motion"]["suites"])
        or len(suites) != len(set(suites))
        or len(a.arms) != len(set(a.arms))
    ):
        p.error("invalid or repeated suite/arm")
    device = torch.device(a.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable. Use DEVICE=cpu for checks.")
    if device.type == "cpu":
        torch.set_num_threads(1)
    root.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).resolve().parents[1]
    files = {str(f.relative_to(src)): digest(f) for f in src.rglob("*.py")}
    lock(
        root / "manifest.json",
        dict(
            config=c,
            base=base,
            files=files,
            device=str(device),
            torch=str(torch.__version__),
        ),
    )
    if c["short"]:
        print("Short diagnostic only. Do not compare scores with the 180 s runs.")
    models = {tag: (tag, None) for tag in ARMS}
    meta = []
    if a.mode != "bench":
        for arm in a.arms:
            for seed in c["train_seeds"]:
                folder = root / f"{arm}_{seed}"
                if a.mode in ("train", "all"):
                    train(folder, c, base, arm, seed, device)
                for label in ("best", "last"):
                    path = folder / (label + ".pt")
                    ck = torch.load(path, map_location=device, weights_only=True)
                    m = Residual(c).to(device)
                    m.load_state_dict(ck["model"])
                    name = f"{arm}_{seed}_{label}"
                    models[name] = (arm, m.eval())
                    meta.append(dict(model=name, step=ck["step"], sha=digest(path)))
    if a.mode != "train":
        split = "heldout" if a.heldout else "dev"
        directory = root / ("bench" if a.mode == "bench" else "eval") / split
        directory.mkdir(parents=True, exist_ok=True)
        rows = cases(c, suites)
        lock(
            directory / "manifest.json",
            dict(rows=rows, models=list(models), checkpoints=meta),
        )
        if meta:
            write(directory / "checkpoints.csv", meta)
        seeds = c["test_seeds" if a.heldout else "dev_seeds"]
        for i, key in enumerate(seeds, 1):
            path = directory / f"episodes_{key}.csv"
            print(
                f"{split} {i}/{len(seeds)} seed={key} models={len(models)} cases={len(rows)}",
                flush=True,
            )
            if not path.exists():
                write(path, evaluate(c, base, rows, models, key, device))
            summarize(directory)
    package(root)
