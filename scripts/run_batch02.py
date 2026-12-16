"""Run paired hold audits and independent offline video cropping benchmarks."""

import argparse, csv, json, time, hashlib
from pathlib import Path
import numpy as np
from scripts.offline_crop import benchmark, clips


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def table(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=["A", "B", "both"], default="both")
    p.add_argument(
        "--models",
        nargs="+",
        type=Path,
        default=[Path("runs/scratch71/best_L2.pt"), Path("runs/feedback71/best_L2.pt")],
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[81001, 81002, 81003])
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--plan", action="store_true")
    a = p.parse_args()
    suites = "AB" if a.suite == "both" else a.suite
    if a.n < 1 or len(set(a.seeds)) != len(a.seeds) or min(a.seeds) < 0:
        p.error("Invalid size or seeds")
    seeds = a.seeds[:1] if a.smoke else a.seeds
    n = 4 if a.smoke else a.n
    jobs = [(s, i, seed) for s in suites for i in range(9) for seed in seeds]
    if a.plan:
        print(len(jobs), "jobs, samples per job", n, "seeds", seeds)
        for s in suites:
            print(s, " ".join(s + str(i) for i in range(9)))
        return
    params = dict(suites=suites, n=n, seeds=seeds, smoke=a.smoke, version=1)
    if "A" in suites:
        import torch
        from scripts.hold_audit import load_models, audit

        torch.set_num_threads(1)
        if a.device == "cuda" and not torch.cuda.is_available():
            p.error("CUDA unavailable")
        for path in a.models:
            if not path.is_file():
                p.error(f"Missing {path}. Specify --models or use --suite B")
        models = load_models(a.models, a.device)
        params.update(
            device=a.device,
            models=[hashlib.sha256(x.read_bytes()).hexdigest() for x in a.models],
        )
    root = a.out
    cfg = root / "manifest.json"
    if a.resume:
        if not cfg.exists() or json.loads(cfg.read_text()) != params:
            p.error("Resume manifest mismatch")
    else:
        root.mkdir(parents=True, exist_ok=False)
        write_json(cfg, params)
    start = time.monotonic()
    completed = 0
    results = {s: [] for s in suites}
    for j, (s, i, seed) in enumerate(jobs, 1):
        name = f"{s}{i}_{seed}"
        record = root / (name + ".json")
        trace = root / (name + ".csv")
        if record.exists() and trace.exists():
            rows = json.loads(record.read_text())
        else:
            if s == "A":
                rows, x = audit(
                    models,
                    i,
                    seed,
                    n,
                    12 if a.smoke else (3000 if i == 7 else 300),
                    a.device,
                )
                x = x.reshape(len(x), -1)
                columns = ",".join(
                    k + "_" + dim for k in models for dim in ["dn", "de", "dd"]
                )
            else:
                rows, x = benchmark(
                    clips(i, seed, n, 12 if a.smoke else (1500 if i == 8 else 150))
                )
                columns = (
                    "cx,cy,w,h,fixed_x,fixed_y,direct_x,direct_y,offline_x,offline_y"
                )
            np.savetxt(trace, x, delimiter=",", header=columns, comments="")
            write_json(record, rows)
            completed += 1
        results[s].extend(dict(case=f"{s}{i}", seed=seed, **r) for r in rows)
        eta = (time.monotonic() - start) * (len(jobs) - j) / max(1, completed)
        print(
            f"{j}/{len(jobs)} {100*j/len(jobs):.1f}% {name} ETA {eta:.0f}s", flush=True
        )
    for s, rows in results.items():
        table(root / f"{s}_by_seed.csv", rows)
        summary = []
        for case, method in sorted(set((r["case"], r["method"]) for r in rows)):
            subset = [r for r in rows if (r["case"], r["method"]) == (case, method)]
            out = dict(case=case, method=method, seeds=len(subset))
            for key in subset[0]:
                if key in ("case", "method", "seed"):
                    continue
                vals = [r[key] for r in subset]
                out[key + "_mean"] = np.mean(vals)
                out[key + "_std"] = np.std(vals, ddof=1) if len(vals) > 1 else ""
            summary.append(out)
        table(root / f"{s}_summary.csv", summary)


if __name__ == "__main__":
    main()
