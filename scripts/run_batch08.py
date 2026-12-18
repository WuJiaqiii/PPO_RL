"""Matched-budget cross-task rehearsal and held-out evaluation."""

import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from scripts.b07_env import FOLLOW, HOLD, Filming, HoldCourses, filming_observation
from scripts.run_batch07 import (
    train,
    load,
    hold_panel,
    film_panel,
    write_csv,
    Policy,
    save,
)
from scripts.b08_metrics import sweep, interaction


class Joint:
    """Concatenate fresh on-policy environments before GAE normalization."""

    def __init__(self, n, d, key, h, slots, percent):
        count = n * percent // 100
        self.split = n - count
        self.envs = [Filming(self.split, d, key, h, slots)]
        if count:
            self.envs.append(HoldCourses(count, d, key + 20000000, h, HOLD))

    def observe(self):
        return torch.cat([e.observe() for e in self.envs])

    def privileged(self):
        return torch.cat([e.privileged() for e in self.envs])

    def transition(self, a):
        parts = [e.transition(v) for e, v in zip(self.envs, a.split(self.split))]
        return tuple(torch.cat(x) for x in zip(*parts))

    def reset(self, mask):
        for e, m in zip(self.envs, mask.split(self.split)):
            e.reset(m)


def sensor(e, obs, scale):
    box = e.box.clone()
    box[:, 2:] *= scale
    return filming_observation(box, obs[:, 3:], e.visible)


def evaluate(models, case, seed, a, folder):
    h = 60 if a.smoke else 1500
    args = (seed, a.eval_n, h, a.device, folder)
    curves = []
    if case.startswith("R"):
        raw = hold_panel(models, int(case[1:]), *args)
    else:

        def collect(k, x):
            for r in sweep(x[:, :, 0], x[:, :, 1], x[:, :, 2], min(250, h // 3)):
                curves.append(dict(stage=k, **r))

        scale = {"F4_small": 0.9, "F4_large": 1.1}.get(case, 1.0)
        sub = folder / case
        sub.mkdir(exist_ok=True)
        raw = film_panel(
            models,
            int(case[1]),
            seed,
            a.eval_n,
            h,
            a.device,
            sub,
            observer=collect,
            sensor=lambda e, o: sensor(e, o, scale),
        )
        for r in curves:
            if r["cm"] == 30 and r["pct"] == 90:
                original = raw[r["stage"]]
                for field in ("score", "success"):
                    if not np.isclose(r[field], original[field]):
                        raise ValueError("Mismatch with original scoring")
    rows = [
        dict(lost=None, near=None, center=None, strict=None)
        | {k: float(v) if isinstance(v, np.generic) else v for k, v in r.items()}
        for r in raw
    ]
    return rows, curves


def summarize(rows, arm, seed):
    def mean(c, s, k="score"):
        return np.mean([r[k] for r in rows if r["case"] == c and r["stage"] == s])

    result = []
    for c in sorted({r["case"] for r in rows}):
        scores = [mean(c, i) for i in range(5)]
        result.append(
            dict(
                arm=arm,
                seed=seed,
                case=c,
                **{f"stage{i}": v for i, v in enumerate(scores)},
                gain_pp=100 * (scores[-1] - scores[0]),
                drop_from_peak_pp=100 * (max(scores) - scores[-1]),
                final_success=mean(c, 4, "success"),
                final_exit=mean(c, 4, "exit"),
            )
        )
    factorial = [
        dict(
            arm=arm,
            seed=seed,
            stage=i,
            interaction_pp=interaction(
                {k: mean(f"R{k:02}", i) for k in (9, 11, 18, 19)}
            ),
        )
        for i in range(5)
    ]
    return result, factorial


def paired(matrix):
    by = {(r["arm"], r["seed"], r["case"]): r for r in matrix}
    output = []
    for (arm, seed, c), r in by.items():
        ref = arm.split("_")[0] + "_0"
        if arm == ref or (ref, seed, c) not in by:
            continue
        base = by[ref, seed, c]
        output.append(
            dict(
                arm=arm,
                reference=ref,
                seed=seed,
                case=c,
                **{
                    k + "_delta_pp": 100 * (r[k] - base[k])
                    for k in ["stage4", "final_success", "final_exit"]
                },
            )
        )
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--init", type=Path, default=Path("feedback"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument(
        "--orders",
        nargs="+",
        choices=["mixed", "reverse", "serial", "replay"],
        default=["mixed", "reverse"],
    )
    p.add_argument(
        "--hold-pct", nargs="+", type=int, choices=[0, 25, 50], default=[0, 25]
    )
    p.add_argument("--seeds", nargs="+", type=int, default=[801, 802, 803])
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--updates", type=int, default=15)
    p.add_argument("--eval-n", type=int, default=64)
    for arg in ("smoke", "plan", "resume"):
        p.add_argument("--" + arg, action="store_true")
    a = p.parse_args()
    if a.smoke:
        a.seeds = [801]
        a.updates, a.envs, a.eval_n = 1, 8, 4
    if (
        a.envs % 4
        or min(a.envs, a.eval_n, a.updates, *a.seeds) < 1
        or a.updates >= 2500
        or max(a.seeds) > 1999
        or any(len(x) != len(set(x)) for x in (a.seeds, a.orders, a.hold_pct))
    ):
        p.error(
            "Use unique lists, positive sizes, envs divisible by four, seeds below 2000, updates below 2500"
        )
    a.task = "follow"
    cases = [
        "F0",
        "F1",
        "F2",
        "F3",
        "F4",
        "F5",
        "F4_small",
        "F4_large",
        "R03",
        "R09",
        "R11",
        "R18",
        "R19",
    ]
    tests = [128001] if a.smoke else [128001, 128002, 128003]
    jobs = [
        (order, pct, s) for s in a.seeds for order in a.orders for pct in a.hold_pct
    ]
    c = dict(h=12 if a.smoke else 300, epochs=1 if a.smoke else 4, batch=2048)
    total = len(jobs) * (4 * a.updates + len(cases) * len(tests))
    print(
        len(jobs),
        "runs,",
        4 * a.updates * a.envs * c["h"],
        "decisions per run,",
        total,
        "progress units",
    )
    if a.plan:
        return
    torch.set_num_threads(1)
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    scripts = Path(__file__).parent
    files = [
        scripts / (f + ".py")
        for f in (
            "run_batch08",
            "b08_metrics",
            "run_batch07",
            "b07_env",
            "b04_precision",
            "run_position_hold",
            "b05_distribution",
            "batch03_hold",
            "run_basic_hover",
        )
    ]
    files.append(scripts.parent / "pursuit_rl/simulation/torch_backend.py")
    manifest = dict(
        args={
            k: v
            for k, v in vars(a).items()
            if k not in ("resume", "out", "init", "plan")
        },
        config=c,
        tests=tests,
        cases=cases,
        code={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        init=(
            "feedback"
            if str(a.init) == "feedback"
            else hashlib.sha256(a.init.read_bytes()).hexdigest()
        ),
    )
    path = a.out / "manifest.json"
    if a.resume:
        if not path.exists() or json.loads(path.read_text()) != manifest:
            p.error("Resume configuration, code or initial model mismatch")
    else:
        a.out.mkdir(parents=True, exist_ok=False)
        path.write_text(json.dumps(manifest, indent=2))
    done = 0
    start = time.monotonic()

    def tick(msg):
        nonlocal done
        done += 1
        print(
            f"[{done}/{total} {done/total:.1%}] {msg} elapsed {time.monotonic()-start:.1f}s",
            flush=True,
        )

    matrix = []
    effects = []
    for order, pct, seed in jobs:
        arm = f"{order}_{pct}"
        folder = a.out / f"{arm}_{seed}"

        def factory(*args):
            return Joint(*args, pct)

        models = train(a, folder, order, seed, FOLLOW, c, tick, factory)
        for i, m in models.items():
            m.load_state_dict(load(folder / f"stage{i}.pt")["model"])
            m.to(a.device).eval()
        rows = []
        curves = []
        for case in cases:
            for test in tests:
                cache = folder / f"{case}_{test}.pt"
                if not cache.exists():
                    save(cache, evaluate(models, case, test, a, folder))
                result, grid = load(cache)
                rows.extend(dict(case=case, test=test, **r) for r in result)
                curves.extend(dict(case=case, test=test, **r) for r in grid)
                tick(f"{folder.name} {case} {test}")
        write_csv(folder / "cross_eval.csv", rows)
        write_csv(folder / "thresholds.csv", curves)
        scores, factors = summarize(rows, arm, seed)
        matrix.extend(scores)
        effects.extend(factors)
        write_csv(a.out / "retention.csv", matrix)
        write_csv(a.out / "interaction.csv", effects)
        pairs = paired(matrix)
        if pairs:
            write_csv(a.out / "paired.csv", pairs)
        summary = []
        for key, case in sorted({(r["arm"], r["case"]) for r in matrix}):
            group = [r for r in matrix if r["case"] == case and r["arm"] == key]
            row = dict(arm=key, case=case, seeds=len(group))
            for k in ("stage0", "stage4", "gain_pp", "final_success", "final_exit"):
                values = [r[k] for r in group]
                row[k] = np.mean(values)
                row[k + "_std"] = np.std(values, ddof=1) if len(group) > 1 else None
            summary.append(row)
        write_csv(a.out / "summary.csv", summary)


if __name__ == "__main__":
    main()
