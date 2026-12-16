"""Paired diagnostic replay, fixed-point training and offline video audits."""

import csv
from collections import Counter
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
from scripts.run_batch02 import write_json, table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["replay", "train", "video"], default="replay")
    p.add_argument("--weights", type=Path, default=Path("runs"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103])
    p.add_argument("--updates", type=int, default=120)
    p.add_argument("--plan", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if (
        not 1 <= a.updates <= 9999
        or len(set(a.seeds)) != len(a.seeds)
        or min(a.seeds) < 1
        or max(a.seeds) > 99999
    ):
        p.error("Invalid budget or seeds")
    seeds = a.seeds[:1] if a.smoke else a.seeds
    c = dict(
        n=256, steps=300, updates=a.updates, interval=10, val_n=64, batch=2048, epochs=4
    )
    if a.smoke:
        c.update(n=8, steps=12, updates=2, interval=2, val_n=8, batch=48, epochs=1)
    train = a.mode == "train"
    video = a.mode == "video"
    tests = [81001, 81002, 81003] if not train else [93001, 93002, 93003]
    if a.smoke:
        tests = tests[:1]
    cases = [0, 3, 8]
    n = 8 if a.smoke else 128
    jobs = (
        [
            (name, seed)
            for seed in seeds
            for name in ("scratch", "transfer_scratch", "transfer_feedback")
        ]
        if train
        else []
    )
    total = 4 if video else len(jobs) * c["updates"] + len(cases) * len(tests)
    manifest = dict(mode=a.mode, smoke=a.smoke, version=1)
    if not video:
        manifest.update(
            device=a.device,
            config=c,
            jobs=[list(j) for j in jobs],
            tests=tests,
            n_eval=n,
        )
    print(json.dumps(manifest), f"{total} stages", flush=True)
    if a.plan:
        return
    root = a.out
    if not video:
        import torch
        from scripts.hold_audit import load_models, audit
        from scripts.batch03_hold import train as fit
        from scripts.batch03_metrics import Recorder

        torch.set_num_threads(1)
        if a.device == "cuda" and not torch.cuda.is_available():
            p.error("CUDA unavailable")
        paths = [a.weights / x / "best_L2.pt" for x in ("scratch71", "feedback71")]
        for path in paths:
            if not path.exists():
                p.error(
                    f"Missing {path}. Set --weights to the directory containing scratch71 and feedback71."
                )
        models = load_models(paths, a.device)
        if set(models) != {"scratch71", "feedback71"}:
            p.error("Expected seed 71 baselines")
        manifest["weights"] = {
            str(x.parent.name): hashlib.sha256(x.read_bytes()).hexdigest()
            for x in paths
        }
    cfg = root / "manifest.json"
    if a.resume:
        if not cfg.exists() or json.loads(cfg.read_text()) != manifest:
            p.error("Resume manifest mismatch")
    else:
        root.mkdir(parents=True, exist_ok=False)
        write_json(cfg, manifest)
    done = 0
    start = time.monotonic()

    def progress(k, name):
        nonlocal done
        done += k
        if k:
            print(
                f"{done}/{total} {100*done/total:.1f}% {name} elapsed={time.monotonic()-start:.0f}s ETA~{(time.monotonic()-start)*(total-done)/done:.0f}s",
                flush=True,
            )

    if video:
        from scripts.batch03_video import video_suite

        video_suite(root, a.smoke, progress)
        return
    selected = {}
    for name, seed in jobs:
        key = f"{name}_{seed}"
        init = None if name == "scratch" else models[name.split("_")[1] + "71"]
        models[key], selected[key] = fit(root / key, init, seed, a.device, c, progress)
        write_json(root / "selected.json", selected)
    rows = []
    reasons = Counter()
    for case in cases:
        for seed in tests:
            tag = f"A{case}_{seed}"
            path = root / (tag + ".json")
            if path.exists() and (root / (tag + ".csv")).exists():
                part = json.loads(path.read_text())
            else:
                rec = Recorder()
                part, _ = audit(models, case, seed, n, c["steps"], a.device, rec)
                rec.finish(root, models, n, case, seed, part)
                write_json(path, part)
            with (root / (tag + ".csv")).open() as f:
                reasons.update(
                    (case, r["method"], r["status"], r["reason"])
                    for r in csv.DictReader(f)
                )
            rows.extend(dict(case=case, seed=seed, **r) for r in part)
            progress(1, tag)
    table(
        root / "reasons.csv",
        [
            dict(case=c, method=m, status=s, reason=r, count=count)
            for (c, m, s, r), count in sorted(reasons.items())
        ],
    )
    table(root / "by_seed.csv", rows)
    summary = []
    for case in cases:
        for name in models:
            part = [r for r in rows if r["case"] == case and r["method"] == name]
            line = dict(case=case, method=name, count=n * len(part))
            for metric in (
                "stable",
                "failed",
                "unsettled",
                "rmse_m",
                "final_m",
                "p95_final_m",
            ):
                v = [r[metric] for r in part]
                line[metric] = np.mean(v)
                line[metric + "_sd"] = np.std(v, ddof=1) if len(v) > 1 else ""
            summary.append(line)
    table(root / "summary.csv", summary)
    if train:
        aggregates = []
        for case in cases:
            for arm in ("scratch", "transfer_scratch", "transfer_feedback"):
                part = [
                    r
                    for r in summary
                    if r["case"] == case
                    and r["method"] in {f"{arm}_{s}" for s in seeds}
                ]
                line = dict(case=case, arm=arm, train_seeds=len(part))
                for metric in ("stable", "failed", "rmse_m", "final_m"):
                    v = [r[metric] for r in part]
                    line[metric] = np.mean(v)
                    line[metric + "_sd"] = np.std(v, ddof=1) if len(v) > 1 else ""
                aggregates.append(line)
        table(root / "by_arm.csv", aggregates)


if __name__ == "__main__":
    main()
