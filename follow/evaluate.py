"""Batched evaluation, raw traces and episode-level scoring."""

import csv, json, hashlib, argparse, time
from pathlib import Path
import numpy as np
import torch
from .camera import Detector, BoxFilter, load_gain
from .scene import filming_observation
from .tasks import HZ, spans, TASKS, Mission
from .features import History, restore


def write(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def longest(mask):
    idx = np.arange(1, len(mask) + 1)[:, None]
    return (idx - np.maximum.accumulate(idx * ~mask, axis=0)).max(0) / HZ


def report(x, warm):
    # x: time x trials x [error,center,range,visible,bad,position...,reference...,box...,sensor...,attitude...,action...]
    dead = np.maximum.accumulate(x[:, :, 4] > 0, axis=0)
    live = ~dead
    before = np.vstack([np.ones_like(live[:1]), live[:-1]])
    p = x[:, :, 0]
    center = x[:, :, 1]
    ok = live & (center < 0.1)
    good = ok & (p < 0.30)
    end = ~dead[-1]
    metrics = dict(
        complete=end,
        visible=(before & (x[:, :, 3] > 0)).mean(0),
        center=ok.mean(0),
        lost=(before & (x[:, :, 3] == 0)).any(0),
        near=(before & (x[:, :, 2] < 1)).any(0),
        active_s=before.sum(0) / HZ,
        good_s=good.sum(0) / HZ,
        longest_s=longest(good),
    )
    for cm in (30, 35, 40):
        passed = (ok & (p < cm / 100))[warm:]
        metrics[f"score{cm}"] = passed.mean(0)
        metrics[f"pass{cm}"] = end & (passed.sum(0) * 10 >= 9 * len(passed))
        if cm == 30:
            metrics["pass30_95"] = end & (passed.sum(0) * 100 >= 95 * len(passed))
    rows = []
    for j in range(x.shape[1]):
        a = x[before[:, j], j]
        e = a[:, 5:8] - a[:, 8:11]
        rows.append(
            dict(
                slot=j,
                **{k: float(v[j]) for k, v in metrics.items()},
                mean_m=a[:, 0].mean(),
                rmse_m=np.sqrt(np.mean(a[:, 0] ** 2)),
                p95_m=np.quantile(a[:, 0], 0.95),
                p99_m=np.quantile(a[:, 0], 0.99),
                range_mae_m=np.abs(a[:, 2] - 2).mean(),
                center_mean=a[:, 1].mean(),
                **dict(zip(["rmse_x", "rmse_y", "rmse_z"], np.sqrt((e**2).mean(0)))),
            )
        )
    return rows


@torch.inference_mode()
def simulate(m, tasks, n, seed, device, smoke=False, gain=None, temporal=False):
    e = Mission(tasks, n, device, seed, smoke)
    obs = e.observe()
    streams = {
        k: Detector(k, seed, device)
        for k in ("small", "large", "jitter", "combined", "drift")
    }
    filt = BoxFilter(gain if gain is not None else 1.0, temporal)
    data = torch.empty((e.horizon, len(tasks) * n, 26), device=device)

    def camera(i):
        b = e.box.clone()
        if "T08" in tasks:
            j = tasks.index("T08") * n
            profile = ("small", "jitter", "large", "combined", "drift", "clean")[
                min(5, i // 12 if smoke else i // 750)
            ]
            if profile != "clean":
                b[j : j + n, 2:] *= streams[profile].sample(n)
        b = filt(b, e.visible)
        return b

    history = History(getattr(m, "feature", "raw"))
    b = camera(0)
    for i in range(e.horizon):
        o = filming_observation(b, obs[:, 3:], e.visible)
        a = m(history.step(o)).tanh()
        obs, _, bad, _ = e.transition(a)
        b = camera(i + 1)
        R = e.u.rot
        euler = torch.stack(
            [
                torch.atan2(R[:, 2, 1], R[:, 2, 2]),
                torch.asin((-R[:, 2, 0]).clamp(-1, 1)),
                torch.atan2(R[:, 1, 0], R[:, 0, 0]),
            ],
            1,
        )
        if (i + 1) % 1500 == 0:
            print(f"  simulated {(i+1)//HZ}/{e.horizon//HZ} s", flush=True)
        data[i] = torch.cat(
            [
                e.err[:, None],
                (e.box[:, :2] - 0.5).norm(dim=1, keepdim=True),
                e.range[:, None],
                e.visible[:, None],
                bad[:, None],
                e.u.pos,
                e.ref,
                e.box,
                b,
                euler,
                a,
            ],
            1,
        )
    for j, task in enumerate(tasks):
        x = data[: len(e.paths[j]), j * n : (j + 1) * n].cpu().numpy()
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite simulation {task}")
        yield task, x


def record(folder, task, x, smoke):
    folder.mkdir(exist_ok=True, parents=True)
    rows = report(x, 0 if smoke else 250)
    write(folder / "episodes.csv", rows)
    phases = []
    dead = np.maximum.accumulate(x[:, :, 4] > 0, axis=0)
    for i, (a, b, k) in enumerate(spans(task, smoke)):
        mask = ~dead[a:b] & (x[a:b, :, 1] < 0.1) & (x[a:b, :, 0] < 0.3)
        phases.append(
            dict(
                phase=i + 1,
                name=k,
                start=a / HZ,
                end=b / HZ,
                score=mask.mean(),
                alive=(~dead[b - 1]).mean(),
            )
        )
    write(folder / "phases.csv", phases)
    # Choose the observed median and the lowest occupancy episode without cherry-picking.
    order = np.argsort([r["score30"] for r in rows], kind="stable")
    for label, j in [
        ("median", order[len(order) // 2]),
        ("first", 0),
        ("worst", order[0]),
    ]:
        stop = min(len(x), int((~dead[:, j]).sum()) + 1)
        np.savez_compressed(
            folder / f"{label}.npz", x=x[:stop, j], slot=j, task=task, smoke=smoke
        )
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "slot"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    p.add_argument("--seeds", nargs="+", type=int, default=[160001, 160002, 160003])
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--calibration", type=Path)
    for name in ("temporal", "smoke", "resume"):
        p.add_argument("--" + name, action="store_true")
    from .config import options, integer

    a = options(
        p,
        dict(
            tasks=lambda v: isinstance(v, list) and v and all(x in TASKS for x in v),
            seeds=lambda v: isinstance(v, list) and v and all(integer(x) for x in v),
            n=integer,
            temporal=lambda v: type(v) == bool,
        ),
    )
    if a.smoke:
        a.n, a.seeds = 4, [160001]
    if (
        a.n < 1
        or min(a.seeds) < 1
        or any(len(set(v)) != len(v) for v in [a.weights, a.tasks, a.seeds])
    ):
        p.error("Invalid n or duplicate jobs")
    torch.set_num_threads(1)
    gain = load_gain(a.calibration).to(a.device) if a.calibration else None
    files = [
        Path(__file__).with_name(t + ".py")
        for t in ("evaluate", "plant", "ppo", "camera", "scene", "tasks", "features")
    ]
    cfg = dict(
        weights=[str(w) for w in a.weights],
        hashes=[hashlib.sha256(f.read_bytes()).hexdigest() for f in a.weights + files],
        tasks=a.tasks,
        seeds=a.seeds,
        n=a.n,
        device=a.device,
        smoke=a.smoke,
        temporal=a.temporal,
        gain=None if gain is None else gain.tolist(),
    )
    manifest = a.out / "manifest.json"
    if a.resume:
        if json.loads(manifest.read_text()) != cfg:
            p.error("Configuration mismatch")
    else:
        a.out.mkdir(parents=True)
        manifest.write_text(json.dumps(cfg, indent=2))
    results = []
    start = time.monotonic()
    total = len(a.weights) * len(a.seeds)
    for i, path in enumerate(a.weights):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("smoke") and not a.smoke:
            p.error("Smoke checkpoint requires --smoke")
        m = restore(checkpoint)
        m.to(a.device).eval()
        for s, seed in enumerate(a.seeds):
            folder = a.out / f"model{i}" / str(seed)
            job = folder / "done.json"
            if not job.exists():
                rows = []
                for task, x in simulate(
                    m, a.tasks, a.n, seed, a.device, a.smoke, gain, a.temporal
                ):
                    rows.append(
                        dict(
                            model=i,
                            seed=seed,
                            task=task,
                            **record(folder / task, task, x, a.smoke),
                        )
                    )
                tmp = job.with_suffix(".tmp")
                tmp.write_text(json.dumps(rows, allow_nan=False))
                tmp.replace(job)
            results += json.loads(job.read_text())
            write(a.out / "by_seed.csv", results)
            print(
                f"[{i*len(a.seeds)+s+1}/{total}] model{i} {seed} elapsed {time.monotonic()-start:.1f}s",
                flush=True,
            )
    summary = []
    for i in range(len(a.weights)):
        for task in a.tasks:
            group = [r for r in results if r["model"] == i and r["task"] == task]
            summary.append(
                dict(
                    model=i,
                    task=task,
                    n=len(group) * a.n,
                    **{
                        k: np.mean([r[k] for r in group])
                        for k in group[0]
                        if k not in ("model", "seed", "task")
                    },
                )
            )
    write(a.out / "summary.csv", summary)


if __name__ == "__main__":
    main()
