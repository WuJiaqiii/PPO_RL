"""Batch04 independent hover precision and offline synthetic editing benchmarks."""

import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
from scripts.run_batch02 import table, write_json


def summarize(rows, path, keys):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    results = []
    for key, part in groups.items():
        line = dict(zip(keys, key), replicates=len(part))
        for metric in part[0]:
            if (
                metric in keys
                or metric in ("seed", "method", "n", "seconds", "replicates")
                or metric.endswith("_sd")
            ):
                continue
            vals = [r[metric] for r in part if r[metric] is not None]
            line[metric] = np.mean(vals) if vals else None
            line[metric + "_sd"] = np.std(vals, ddof=1) if len(vals) > 1 else None
        results.append(line)
    table(path, results)
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--mode", choices=["audit", "train", "video", "all"], default="audit"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=Path("runs"))
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=[201, 202, 203])
    p.add_argument("--eval-seeds", type=int, nargs="+", default=[96001, 96002, 96003])
    p.add_argument(
        "--arms",
        nargs="+",
        choices=["P0", "P1", "P2", "P3", "P4"],
        default=["P0", "P1", "P2", "P3", "P4"],
    )
    p.add_argument(
        "--base",
        choices=[
            "scratch71",
            "feedback71",
            "transfer_scratch_101",
            "transfer_feedback_102",
            "transfer_feedback_103",
        ],
        default="feedback71",
    )
    p.add_argument(
        "--cases", nargs="+", type=int, choices=range(11), default=list(range(11))
    )
    p.add_argument("--updates", type=int, default=60)
    p.add_argument("--n", type=int, default=128, help="evaluation episodes per seed")
    p.add_argument("--long-seconds", type=int, choices=[60, 120], default=60)
    for flag in ["smoke", "resume", "plan", "render"]:
        p.add_argument("--" + flag, action="store_true")
    a = p.parse_args()
    if (
        any(len(set(x)) != len(x) for x in (a.arms, a.cases, a.seeds, a.eval_seeds))
        or min(a.seeds + a.eval_seeds + [a.n, a.updates]) < 1
        or max(a.seeds + a.eval_seeds) > 999999
        or a.updates > 9999
    ):
        p.error("Check unique, positive inputs")
    if 95001 in a.eval_seeds:
        p.error("95001 reserved for validation")
    train = a.mode in ("train", "all")
    video = a.mode in ("video", "all")
    hold = a.mode != "video"
    if a.smoke:
        a.seeds = a.seeds[:1]
        a.eval_seeds = a.eval_seeds[:1]
        a.updates = 2
        a.n = 4
    c = dict(
        n=256, steps=300, batch=2048, epochs=4, interval=10, val_n=64, updates=a.updates
    )
    if a.smoke:
        c.update(n=8, steps=12, batch=48, epochs=1, val_n=4)
    jobs = [(arm, seed) for seed in a.seeds for arm in a.arms] if train else []
    total = (
        len(jobs) * c["updates"]
        + (len(a.eval_seeds) * len(a.cases) if hold else 0)
        + 10 * video
    )
    params = {
        k: v
        for k, v in vars(a).items()
        if k not in ("weights", "out", "plan", "resume", "render")
    }
    params.update(version=1, config=c)
    print(
        f'{len(jobs)} training jobs, {total} stages, {len(jobs)*c["updates"]*c["steps"]*c["n"]:,} new decisions',
        flush=True,
    )
    if a.plan:
        print(json.dumps(params, indent=2))
        return
    if hold:
        import torch
        from scripts.b04_precision import baselines, fit, restore, evaluate

        torch.set_num_threads(1)
        if a.device == "cuda" and not torch.cuda.is_available():
            p.error("CUDA unavailable")
        names = ["scratch71/best_L2.pt", "feedback71/best_L2.pt"] + [
            "b03_train/" + k + "/best.pt"
            for k in (
                "transfer_scratch_101",
                "transfer_feedback_102",
                "transfer_feedback_103",
            )
        ]
        missing = [str(a.weights / x) for x in names if not (a.weights / x).is_file()]
        if missing:
            p.error("Missing weights: " + ", ".join(missing))
        params["hashes"] = {
            x: hashlib.sha256((a.weights / x).read_bytes()).hexdigest() for x in names
        }
        models = baselines(a.weights, a.device)
        base = models[a.base]
    root = a.out
    manifest = root / "manifest.json"
    if a.resume:
        if not manifest.exists() or json.loads(manifest.read_text()) != params:
            p.error("Resume parameters or weights differ")
    else:
        root.mkdir(parents=True, exist_ok=False)
        write_json(manifest, params)
    start = time.monotonic()
    done = 0

    def progress(k, name):
        nonlocal done
        done += k
        if k:
            print(
                f"{done}/{total} {done/total:.1%} {name} elapsed={time.monotonic()-start:.0f}s ETA~{(time.monotonic()-start)*(total-done)/done:.0f}s",
                flush=True,
            )

    selected = {}
    for arm, seed in jobs:
        folder = root / f"{arm}_{seed}"
        for label in fit(folder, arm, seed, base, a.device, c, progress):
            name = f"{label}_{seed}"
            models[name], selected[name] = restore(
                folder / (label + ".pt"), base, a.device
            )
        write_json(root / "selected.json", selected)
    if hold:
        rows = []
        for case in a.cases:
            for seed in a.eval_seeds:
                tag = f"R{case:02}_{seed}"
                path = root / (tag + ".json")
                if path.exists() and all(
                    (root / f"{tag}_{m}.npz").exists() for m in models
                ):
                    part = json.loads(path.read_text())
                else:
                    h = 15 if a.smoke else (a.long_seconds * 50 if case == 10 else 500)
                    part = evaluate(models, case, seed, a.n, h, a.device, root)
                    write_json(path, part)
                rows.extend(part)
                table(root / "by_seed.csv", rows)
                progress(1, tag)
        result = summarize(rows, root / "summary.csv", ["case", "method"])
        if train:
            armrows = [
                dict(r, arm=r["method"].split("_")[0])
                for r in result
                if r["method"] in selected
            ]
            summarize(armrows, root / "by_arm.csv", ["case", "arm"])
    if video:
        from scripts.b04_video import run

        run(root, a.smoke, a.render, progress)


if __name__ == "__main__":
    main()
