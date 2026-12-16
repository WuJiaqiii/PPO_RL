"""Batch05 paired diagnostics and independent ablations."""

import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from scripts.run_batch02 import write_json
from scripts.batch03_metrics import write_csv

ALGS = ["PPO_Adam", "LSTM_Adam", "SAC_Adam", "TD3_Adam"]
OPTS = ["PPO_Adam", "PPO_AdamW", "PPO_RMSprop", "PPO_SGD"]


def plan(stages, seeds, confirm, finalists):
    arms = {"B": [f"B0{i}" for i in range(6)], "C": ALGS, "D": OPTS, "E": finalists}
    return [
        (s, arm, seed)
        for s in stages
        if s != "A"
        for arm in arms[s]
        for seed in (confirm if s == "E" else seeds)
    ]


def summarize(root, stage, results):
    import pandas as pd
    from scipy.stats import t

    data = pd.DataFrame(results)
    if stage == "B":
        data.rename(
            columns={"method": "arm", "seed": "eval_seed", "train_seed": "seed"},
            inplace=True,
        )
        name = "distribution_summary"
        metrics = ["stable", "failed", "rmse_m", "final_m"]
    else:
        data["case"] = "Pendulum-v1"
        name = {
            "C": "algorithm_compare",
            "D": "optimizer_compare",
            "E": "confirmation",
        }[stage]
        metrics = ["score", "seconds"]
        curves = pd.concat(
            [pd.read_csv(f) for f in sorted(root.glob("*/curve.csv"))],
            ignore_index=True,
        )
        curves.to_csv(root / "sample_efficiency.csv", index=False)
        curves[
            [
                "arm",
                "seed",
                "steps",
                "grad_mean",
                "grad_p95",
                "updates",
                "value_loss",
                "critic_loss",
                "approx_kl",
            ]
        ].to_csv(root / "gradient_statistics.csv", index=False)
        budget = curves.groupby(["arm", "seed"]).seconds.max().min()
        timed = curves[curves.seconds <= budget].groupby(["arm", "seed"]).tail(1).copy()
        timed = (
            curves[["arm", "seed"]]
            .drop_duplicates()
            .merge(timed, on=["arm", "seed"], how="left")
        )
        timed["available"] = timed["steps"].notna()
        timed["common_seconds"] = budget
        timed.to_csv(root / "walltime_efficiency.csv", index=False)
    data.to_csv(root / (name + ".csv"), index=False)
    seedmeans = data.groupby(["case", "arm", "seed"])[metrics].mean()
    stats = []
    for case, part in seedmeans.groupby(level="case"):
        ref = part.xs(data.arm.iloc[0], level="arm").droplevel("case")
        for arm, group in part.groupby(level="arm"):
            g = group.droplevel(["arm", "case"])
            for metric in metrics:
                for label, x in [
                    ("absolute", g[metric]),
                    ("paired_delta", g[metric] - ref[metric]),
                ]:
                    n = len(x)
                    margin = (
                        float(t.ppf(0.975, n - 1) * x.std() / np.sqrt(n))
                        if n > 1
                        else np.nan
                    )
                    stats.append(
                        dict(
                            case=case,
                            arm=arm,
                            reference=data.arm.iloc[0],
                            metric=metric,
                            kind=label,
                            seeds=n,
                            mean=x.mean(),
                            std=x.std(),
                            median=x.median(),
                            q25=x.quantile(0.25),
                            q75=x.quantile(0.75),
                            minimum=x.min(),
                            maximum=x.max(),
                            low95=x.mean() - margin,
                            high95=x.mean() + margin,
                        )
                    )
    write_csv(root / "confidence_intervals.csv", stats)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stages", default="A", help="Any combination of ABCDE or all")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=Path("runs"))
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--seeds", nargs="+", type=int, default=[301, 302, 303])
    p.add_argument(
        "--finalists",
        nargs=2,
        choices=sorted(set(ALGS + OPTS)),
        default=["PPO_Adam", "SAC_Adam"],
    )
    p.add_argument("--updates", type=int, default=60)
    p.add_argument("--blocks", type=int, default=20)
    for f in ["plan", "smoke", "resume"]:
        p.add_argument("--" + f, action="store_true")
    a = p.parse_args()
    stages = "ABCDE" if a.stages == "all" else a.stages.upper()
    if not stages or not set(stages) <= set("ABCDE") or len(set(stages)) != len(stages):
        p.error("Use ABCDE or a subset")
    if not (
        1 <= a.updates < 10000
        and 1 <= a.blocks < 1000
        and min(a.seeds) > 0
        and max(a.seeds) < 500
        and len(set(a.seeds)) == len(a.seeds)
        and len(set(a.finalists)) == 2
    ):
        p.error("Check seeds (1..499), budgets and finalists")
    seeds = a.seeds[:1] if a.smoke else a.seeds
    confirm = [501] if a.smoke else list(range(501, 506))
    jobs = plan(stages, seeds, confirm, a.finalists)
    c = dict(
        n=256,
        steps=300,
        batch=2048,
        epochs=4,
        updates=a.updates,
        tests=[99001, 99002, 99003],
        eval_n=128,
        eval_steps=500,
    )
    if a.smoke:
        c.update(
            n=8,
            steps=12,
            batch=48,
            epochs=1,
            updates=3,
            tests=[98002],
            eval_n=8,
            eval_steps=50,
        )
    blocks, size = (2, 200) if a.smoke else (a.blocks, 2000)
    total = (5 if a.smoke else 15) * ("A" in stages) + sum(
        c["updates"] if s == "B" else blocks for s, _, _ in jobs
    )
    cfg = dict(
        version=1,
        stages=stages,
        smoke=a.smoke,
        device=a.device,
        seeds=seeds,
        confirm=confirm,
        finalists=a.finalists,
        config=c,
        blocks=blocks,
        size=size,
    )
    print(
        f'{stages} | {len(jobs)} runs | {total} progress units | hold {c["updates"]*c["n"]*c["steps"]} decisions/run | Pendulum {blocks*size} steps/run'
    )
    if a.plan:
        print(json.dumps(cfg, indent=2))
        return
    torch.set_num_threads(1)
    if set(stages) & set("CDE"):
        import gymnasium, sb3_contrib, stable_baselines3

        cfg.update(
            gym=gymnasium.__version__,
            sb3=stable_baselines3.__version__,
            contrib=sb3_contrib.__version__,
        )
    cfg["torch"] = str(torch.__version__)
    if set(stages) & set("AB"):
        if a.device == "cuda" and not torch.cuda.is_available():
            p.error("CUDA unavailable")
        files = ["feedback71/best_L2.pt"]
        if "A" in stages:
            files += ["scratch71/best_L2.pt"] + [
                f"b03_train/{k}/best.pt"
                for k in (
                    "transfer_scratch_101",
                    "transfer_feedback_102",
                    "transfer_feedback_103",
                )
            ]
            files += [
                f"b04/P{0 if i==5 else i}_{s}/P{i}.pt"
                for i in range(6)
                for s in (201, 202, 203)
            ]
        missing = [f for f in files if not (a.weights / f).is_file()]
        if missing:
            p.error(f"Missing under {a.weights}: {missing}")
        cfg["hashes"] = {
            f: hashlib.sha256((a.weights / f).read_bytes()).hexdigest() for f in files
        }
    manifest = a.out / "manifest.json"
    if a.resume:
        if not manifest.exists() or json.loads(manifest.read_text()) != cfg:
            p.error("Resume manifest mismatch")
    else:
        a.out.mkdir(parents=True, exist_ok=False)
        write_json(manifest, cfg)
    done = 0
    start = time.monotonic()

    def progress(msg):
        nonlocal done
        done += 1
        print(
            f"{done}/{total} {done/total:.1%} {msg} ETA~{(time.monotonic()-start)*(total-done)/done:.0f}s",
            flush=True,
        )

    for stage in stages:
        root = a.out / stage
        root.mkdir(exist_ok=True)
        if stage == "A":
            from scripts.b05_diagnostics import audit

            if not (root / "complete.json").exists():
                audit(root, a.weights, a.device, a.smoke, progress)
                write_json(root / "complete.json", dict(done=True))
            else:
                done += 5 if a.smoke else 15
            continue
        results = []
        for s, arm, seed in jobs:
            if s != stage:
                continue
            folder = root / f"{arm}_{seed}"
            folder.mkdir(exist_ok=True)
            result = folder / "result.json"
            target = done + (c["updates"] if stage == "B" else blocks)
            if not result.exists():
                if stage == "B":
                    from scripts.b05_distribution import train

                    part = train(
                        folder,
                        a.weights / "feedback71/best_L2.pt",
                        arm,
                        seed,
                        c,
                        a.device,
                        progress,
                    )
                else:
                    from scripts.b05_pendulum import run

                    part = [run(folder, arm, seed, blocks, size, a.smoke, progress)]
                write_json(result, part)
            results += json.loads(result.read_text())
            done = target
        summarize(root, stage, results)
    print("Complete", a.out)


if __name__ == "__main__":
    main()
