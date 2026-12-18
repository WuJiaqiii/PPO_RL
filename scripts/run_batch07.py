"""Frozen test panel, equal PPO budgets and stage-by-task retention."""

import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from scripts.b07_env import HOLD, FOLLOW, HoldCourses, Filming, curriculum
from scripts.run_position_hold import Policy, collect, update, save
from scripts.b04_precision import evaluate
from scripts.batch03_metrics import write_csv

ARMS = ("serial", "reverse", "replay", "mixed")


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True)


def train(a, folder, arm, seed, tasks, c, tick, factory=None):
    folder.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    m = Policy("scratch").to(a.device)
    opt = torch.optim.Adam(
        [
            dict(
                params=[
                    p for k, p in m.named_parameters() if not k.startswith("critic.")
                ],
                lr=3e-5,
            ),
            dict(params=m.critic.parameters(), lr=0.001),
        ]
    )
    history = []
    last = folder / "latest.pt"
    if last.exists():
        ck = load(last)
        m.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        history = ck["history"]
    else:
        if str(a.init) == "feedback":
            torch.manual_seed(71)
            m.load_state_dict(Policy("feedback").state_dict())
        else:
            m.load_state_dict(load(a.init)["model"])
        save(folder / "stage0.pt", dict(model=m.state_dict()))
    for i in range(4 * a.updates):
        if i < len(history):
            tick("restored")
            continue
        stage = i // a.updates
        slots = curriculum(tasks, arm, stage)
        key = 7000000 + seed * 10000 + i
        torch.manual_seed(key)
        env = (factory or (HoldCourses if a.task == "hold" else Filming))(
            a.envs, a.device, key, c["h"], slots
        )
        batch, r, f = collect(env, m, c["h"])
        history.append(
            dict(
                step=i + 1,
                stage=stage + 1,
                reward=r,
                failures=f,
                decisions=(i + 1) * a.envs * c["h"],
                **update(m, opt, batch, c),
            )
        )
        if (i + 1) % a.updates == 0:
            save(folder / f"stage{stage+1}.pt", dict(model=m.state_dict()))
        save(last, dict(model=m.state_dict(), opt=opt.state_dict(), history=history))
        write_csv(folder / "train.csv", history)
        tick(f"{folder.name} stage {stage+1} update {i+1} reward {r:.3f}")
    return {i: Policy("scratch") for i in range(5)}


@torch.no_grad()
def film_panel(models, case, seed, n, h, d, folder, *, observer=None, sensor=None):
    rows = []
    count = len(models)
    e = Filming(n * count, d, seed, h, (min(case, 4),), case == 5)
    e.copies = count
    for key, v in vars(e.u).items():
        setattr(e.u, key, v[:n].repeat((count,) + (1,) * (v.ndim - 1)))
    e.phase = e.phase[:n].repeat(count)
    dead_all = torch.zeros(n * count, dtype=torch.bool, device=d)
    lost_all = dead_all.clone()
    near_all = dead_all.clone()
    history = []
    trace = []
    obs = e.observe()
    for t in range(h):
        if sensor is not None:
            obs = sensor(e, obs)
        action = torch.cat(
            [m(part).tanh() for m, part in zip(models.values(), obs.chunk(count))]
        )
        obs, _, bad, _ = e.transition(action)
        lost_all |= ~dead_all & ~e.visible
        near_all |= ~dead_all & (e.range < 1.0)
        dead_all |= bad
        centered = (e.box[:, :2] - 0.5).norm(dim=1) < 0.10
        history.append(
            torch.stack([e.err, centered.float(), dead_all.float(), e.range], 1)
        )
        idx = (count - 1) * n
        trace.append(
            torch.cat(
                [e.u.pos[idx], e.ref[idx], e.box[idx], dead_all[idx : idx + 1].float()]
            )
        )
    track = torch.stack(trace).cpu().numpy()
    track = track[: int((track[:, -1] == 0).sum()) + 1]
    np.savetxt(
        folder / f"F{case}_{seed}.csv",
        track,
        delimiter=",",
        header="x,y,z,ref_x,ref_y,ref_z,cx,cy,w,h,terminated",
        comments="",
    )
    for k, x, dead, lost, near in zip(
        models,
        torch.stack(history).chunk(count, dim=1),
        dead_all.chunk(count),
        lost_all.chunk(count),
        near_all.chunk(count),
    ):
        if not torch.isfinite(x).all():
            raise FloatingPointError("nonfinite follow rollout")
        p, center, exit_flag, dist = x.unbind(2)
        valid = exit_flag == 0
        good = valid & (p < 0.30) & (center > 0)
        if observer is not None:
            observer(k, x.cpu().numpy())
        window = good[min(250, h // 3) :]
        fraction = window.float().mean(0)
        rows.append(
            dict(
                stage=k,
                score=fraction.mean().item(),
                success=((~dead) & (fraction >= 0.9)).float().mean().item(),
                exit=dead.float().mean().item(),
                lost=lost.float().mean().item(),
                near=near.float().mean().item(),
                error_m=p[valid].mean().item() if valid.any() else None,
                center=(valid & (center > 0)).float().mean().item(),
            )
        )
    return rows


def hold_panel(models, case, seed, n, h, d, folder):
    rows = []

    def observe(k, y):
        p, v, r, dead = y.transpose(2, 0, 1)
        good = (p < 0.1) & (r < 0.087) & (dead == 0)
        rows.append(
            dict(
                stage=k,
                score=good[min(250, h // 3) :].mean(),
                success=good[-50:].all(0).mean(),
                strict=(good & (v < 0.1))[-50:].all(0).mean(),
                exit=dead[-1].mean(),
                error_m=p[dead == 0].mean() if (dead == 0).any() else None,
            )
        )

    evaluate(models, case, seed, n, h, d, observer=observe)
    return rows


def retention(rows, tasks, arm):
    out = []
    order = tasks[::-1] if arm == "reverse" else tasks
    for task in sorted({r["case"] for r in rows}):
        scores = [
            np.mean([r["score"] for r in rows if r["case"] == task and r["stage"] == k])
            for k in range(5)
        ]
        seen = order.index(task) + 1 if task in tasks and arm != "mixed" else None
        final = [r for r in rows if r["case"] == task and r["stage"] == 4]
        ref = (
            11
            if task in [9, 13, 14, 15, 16, 17, 18]
            else (5 if tasks == FOLLOW and task == 4 else None)
        )
        other = [r["score"] for r in rows if r["case"] == ref and r["stage"] == 4]
        out.append(
            dict(
                case=task,
                **{f"stage{k}": s for k, s in enumerate(scores)},
                first_stage=seen,
                success=np.mean([r["success"] for r in final]),
                exit=np.mean([r["exit"] for r in final]),
                vs_full_pp=100 * (scores[-1] - np.mean(other)) if other else None,
                gain_pp=100 * (scores[-1] - scores[0]),
                backward_pp=(
                    100 * (scores[-1] - scores[seen]) if seen and seen < 4 else None
                ),
                forgetting_pp=(
                    100 * (max(scores[seen:]) - scores[-1])
                    if seen and seen < 4
                    else None
                ),
            )
        )
    return out


def summarize(root, matrix):
    """Aggregate training seeds only after averaging the paired test seeds."""
    report = []
    for arm, case in sorted({(r["arm"], r["case"]) for r in matrix}):
        block = [r for r in matrix if (r["arm"], r["case"]) == (arm, case)]
        row = dict(arm=arm, case=case, seeds=len(block))
        for key in (
            "stage0",
            "stage4",
            "gain_pp",
            "forgetting_pp",
            "backward_pp",
            "success",
            "exit",
            "vs_full_pp",
        ):
            vals = [r[key] for r in block if r[key] is not None]
            row[key] = np.mean(vals) if vals else None
            row[key + "_std"] = np.std(vals, ddof=1) if len(vals) > 1 else None
        report.append(row)
    write_csv(root / "summary.csv", report)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["hold", "follow"], required=True)
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--seeds", nargs="+", type=int, default=[701, 702, 703])
    p.add_argument("--updates", type=int, default=15)
    p.add_argument("--envs", type=int, default=256)
    p.add_argument("--eval-n", type=int, default=64)
    for flag in ("resume", "smoke", "plan"):
        p.add_argument("--" + flag, action="store_true")
    a = p.parse_args()
    if a.smoke:
        a.updates, a.envs, a.eval_n, a.seeds = 1, 4, 4, [701]
    if (
        min(a.updates, a.envs, a.eval_n, *a.seeds) < 1
        or a.updates > 2499
        or len(set(a.arms)) != len(a.arms)
        or len(set(a.seeds)) != len(a.seeds)
    ):
        p.error("Check positive budgets, unique seeds and arms")
    torch.set_num_threads(1)
    tasks = HOLD if a.task == "hold" else FOLLOW
    cases = (
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18]
        if a.task == "hold"
        else [0, 1, 2, 3, 4, 5, 103, 111]
    )
    tests = [117001] if a.smoke else [117001, 117002, 117003]
    c = dict(h=12 if a.smoke else 300, epochs=1 if a.smoke else 4, batch=2048)
    runs = len(a.arms) * len(a.seeds)
    total = runs * (4 * a.updates + len(tests) * len(cases))
    print(
        runs,
        "runs;",
        4 * a.updates * c["h"] * a.envs,
        "decisions/run;",
        total,
        "progress units",
    )
    if a.plan:
        return
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    manifest = {
        k: str(v)
        for k, v in vars(a).items()
        if k not in ("resume", "plan", "out", "init")
    }
    manifest.update(
        code={
            name: hashlib.sha256(
                Path(__file__).with_name(name).read_bytes()
            ).hexdigest()
            for name in (
                "run_batch07.py",
                "b07_env.py",
                "b04_precision.py",
                "run_position_hold.py",
                "b05_distribution.py",
                "batch03_hold.py",
            )
        },
        sha256=(
            "feedback71_untrained"
            if str(a.init) == "feedback"
            else hashlib.sha256(a.init.read_bytes()).hexdigest()
        ),
        tests=tests,
        cases=cases,
        config=c,
        slots={arm: [curriculum(tasks, arm, k) for k in range(4)] for arm in a.arms},
    )
    path = a.out / "manifest.json"
    config = json.dumps(manifest, indent=2, sort_keys=True)
    if a.resume:
        if not path.exists() or path.read_text() != config:
            p.error("Missing or mismatched manifest")
    else:
        a.out.mkdir(parents=True, exist_ok=False)
        path.write_text(config)
    done = 0
    start = time.monotonic()

    def tick(msg):
        nonlocal done
        done += 1
        print(
            f"[{done}/{total} {100*done/total:.1f}%] {msg} elapsed {time.monotonic()-start:.1f}s",
            flush=True,
        )

    matrix = []
    for arm in a.arms:
        for seed in a.seeds:
            folder = a.out / f"{arm}_{seed}"
            models = train(a, folder, arm, seed, tasks, c, tick)
            for k, m in models.items():
                m.load_state_dict(load(folder / f"stage{k}.pt")["model"])
                m.to(a.device).eval()
            rows = []
            for case in cases:
                for test in tests:
                    h = 1500 if not a.smoke or case == 12 else 60
                    panel = (
                        hold_panel if a.task == "hold" or case >= 100 else film_panel
                    )
                    cache = folder / f"panel_{case}_{test}.pt"
                    if not cache.exists():
                        raw = panel(
                            models, case % 100, test, a.eval_n, h, a.device, folder
                        )
                        save(
                            cache,
                            [
                                {
                                    k: float(v) if isinstance(v, np.generic) else v
                                    for k, v in row.items()
                                }
                                for row in raw
                            ],
                        )
                    rows.extend(
                        dict(case=case, test_seed=test, **r) for r in load(cache)
                    )
                    write_csv(
                        folder / "cross_eval.csv",
                        [
                            dict(lost=None, near=None, center=None, strict=None) | row
                            for row in rows
                        ],
                    )
                    tick(f"{folder.name} test {case}/{test}")
            matrix.extend(
                dict(arm=arm, seed=seed, **r) for r in retention(rows, tasks, arm)
            )
            write_csv(a.out / "retention.csv", matrix)
            summarize(a.out, matrix)
    print("Complete:", a.out / "retention.csv")


if __name__ == "__main__":
    main()
