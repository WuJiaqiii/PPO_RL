"""Paired frozen-policy speed ablation and retention test for Batch05 B weights."""

import argparse
from pathlib import Path
import numpy as np
import torch
from scripts.b04_precision import evaluate
from scripts.run_position_hold import Policy
from scripts.batch03_metrics import write_csv


def score(y, sequence=False):
    p, v, r, dead = y.transpose(2, 0, 1)
    live = dead[-1] == 0
    pos = (p[-50:] < 0.1).all(0)
    attitude = (r[-50:] < 0.087).all(0)
    ok = live & pos & attitude
    vmax = v[-50:].max(0)
    result = dict(
        exit=~live,
        pos_only=live & ~pos & attitude,
        att_only=live & pos & ~attitude,
        both=live & ~pos & ~attitude,
        relaxed=ok,
        vmax1=vmax,
        peak_pos1=p[-50:].max(0),
    )
    for limit in (10, 15, 20, 30):
        result[f"v{limit}"] = ok & (vmax < limit / 100)
    for start in (250,):
        good = (p[start:] < 0.1) & (r[start:] < 0.087) & (dead[start:] == 0)
        result["occupancy"] = good.mean(0)
        result["strict_occupancy"] = (good & (v[start:] < 0.1)).mean(0)
        result["continuous"] = good.all(0)
    if sequence:
        for j in range(5):
            span = slice(300 * j + 250, 300 * (j + 1))
            good = (p[span] < 0.1) & (r[span] < 0.087) & (dead[span] == 0)
            result[f"stage{j+1}"] = good.all(0)
            result[f"strict{j+1}"] = (good & (v[span] < 0.1)).all(0)
        for key in ("stage", "strict"):
            result[key + "_all"] = np.logical_and.reduce(
                [result[f"{key}{i}"] for i in range(1, 6)]
            )
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--weights", type=Path, required=True, help="directory containing B00_301 etc."
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--seconds", type=int, default=30)
    ap.add_argument("--seeds", type=int, nargs="+", default=[106001, 106002, 106003])
    ap.add_argument("--cases", type=int, nargs="+", default=[3, 9, 11, 12])
    a = ap.parse_args()
    if a.seconds < 10 or a.n < 1 or not set(a.cases) <= set(range(10)) | {11, 12}:
        ap.error("Use >=10 s, n>=1 and cases 0..9 or 11/12")
    torch.set_num_threads(1)
    models = {}
    for i in range(6):
        for seed in (301, 302, 303):
            name = f"B{i:02}_{seed}"
            m = Policy("scratch")
            ck = torch.load(
                a.weights / name / "latest.pt", map_location="cpu", weights_only=True
            )
            if ck["log"][-1]["step"] != 60:
                raise ValueError(name)
            m.load_state_dict(ck["model"])
            models[name] = m.to(a.device).eval()
    a.out.mkdir(parents=True, exist_ok=False)
    summary = []
    for case in a.cases:
        for seed in a.seeds:
            rows = []

            def record(name, y):
                scores = score(y, case == 12)
                for j in range(a.n):
                    rows.append(
                        dict(
                            model=name,
                            case=case,
                            seed=seed,
                            slot=j,
                            **{k: float(v[j]) for k, v in scores.items()},
                        )
                    )

            metrics = evaluate(
                models, case, seed, a.n, 50 * a.seconds, a.device, observer=record
            )
            for j, metric in enumerate(metrics):
                block = rows[j * a.n : (j + 1) * a.n]
                means = {k: np.mean([b[k] for b in block]) for k in list(block[0])[4:]}
                assert np.isclose(metric["stable"], means["v10"])
                if a.seconds == 30 and 12 in a.cases and case != 12:
                    for k in ("stage", "strict"):
                        for idx in ("1", "2", "3", "4", "5", "_all"):
                            means[k + idx] = ""
                summary.append(dict(**metric, **means))
            write_csv(a.out / f"R{case:02}_{seed}.csv", rows)
            write_csv(a.out / "summary.csv", summary)
            print(case, seed, len(rows), flush=True)


if __name__ == "__main__":
    main()
