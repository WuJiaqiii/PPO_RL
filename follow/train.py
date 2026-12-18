"""Batch10 mixed baseline and mastery-based curricula."""

import argparse, hashlib, json
from pathlib import Path
import torch
from .ppo import Policy, collect, update, save
from .scene import FOLLOW
from .camera import CameraTraining
from .evaluate import write
from .config import load, validate
from .curriculum import sample, validate_courses, advance, split


def initialize(a, c):
    torch.manual_seed(71)
    model = Policy("feedback").to(a.device)
    if str(a.init) != "feedback":
        init = torch.load(a.init, weights_only=True, map_location="cpu")
        if init.get("smoke") and not a.smoke:
            raise ValueError("Cannot initialize from smoke checkpoint")
        model.load_state_dict(init["model"])
    opt = torch.optim.Adam(
        [
            dict(
                params=[
                    v
                    for k, v in model.named_parameters()
                    if not k.startswith("critic.")
                ],
                lr=c["actor_lr"],
            ),
            dict(params=model.critic.parameters(), lr=c["critic_lr"]),
        ]
    )
    return model, opt


def course_run(a, c, seed):
    root = a.out / f"seed_{seed}"
    root.mkdir(exist_ok=True)
    latest = root / "latest.pt"
    model, opt = initialize(a, c)
    stages = c["courses"]
    start = a.start - 1
    state = dict(
        index=start,
        step=0,
        streak=0,
        baseline={},
        ratio=0.0,
        log=[],
        matrix=[],
        best=None,
        status="running",
    )
    if latest.exists():
        ck = torch.load(latest, weights_only=True, map_location="cpu")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
    elif start:
        scores = validate_courses(model, c, start - 1, a.device)
        state["baseline"] = {k: v["success"] for k, v in scores.items()}

    if state["index"] > a.stop or (state["index"] == a.stop and state["step"]):
        raise ValueError("Requested stop precedes saved progress")

    def flush():
        status = root / "status.json"
        tmp = status.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                dict(
                    status=state["status"],
                    passed=(
                        sorted(state["baseline"])
                        if a.start == 1
                        else sorted(state["baseline"])[a.start - 1 :]
                    ),
                    smoke=a.smoke,
                    active=(
                        stages[state["index"]]["name"]
                        if state["index"] < a.stop
                        else None
                    ),
                    step=state["step"],
                    streak=state["streak"],
                    replay=state["ratio"],
                ),
                indent=2,
            )
        )
        tmp.replace(status)
        if state["log"]:
            write(root / "train.csv", state["log"])
        if state["matrix"]:
            write(root / "retention.csv", state["matrix"])

    flush()
    while state["index"] < a.stop:
        i = state["index"]
        stage = stages[i]
        name = stage["name"]
        folder = root / name
        folder.mkdir(exist_ok=True)
        if not state["step"]:
            state["ratio"] = stage["replay"] if i and c["mode"] == "replay" else 0.0
        maximum = stage["training"]["max_updates"] + a.extra
        if state["step"] >= maximum:
            print(f"{seed} {name}: budget exhausted, no promotion", flush=True)
            return False
        step = state["step"] + 1
        key = 1000000000 + seed * 1000000 + i * 100000 + step
        torch.manual_seed(key)
        ratio = state["ratio"]
        env = sample(c, i, ratio, a.device, key)
        batch, r, bad = collect(env, model, c["horizon"])
        row = dict(
            course=name,
            step=step,
            budget=maximum,
            replay_n=split(c["envs"], i, ratio),
            reward=r,
            failures=bad,
            **update(model, opt, batch, c),
        )
        state["log"].append(row)
        state["step"] = step
        state["status"] = "running"
        if step % c["validation"]["every"] == 0 or step == maximum:
            stats = validate_courses(model, c, i, a.device)
            passed, drop = advance(c, i, state, stats)
            score = stats[name]
            for k, v in stats.items():
                state["matrix"].append(
                    dict(
                        course=name,
                        step=step,
                        test=k,
                        **v,
                        max_drop=drop,
                        streak=state["streak"],
                        promoted=passed,
                    )
                )
            rank = [score["success"], -score["rmse"]]
            snapshot = dict(
                model=model.state_dict(),
                smoke=a.smoke,
                course=name,
                step=step,
                validation=stats,
            )
            if state["best"] is None or rank > state["best"]:
                save(folder / "best.pt", snapshot)
                state["best"] = rank
            if passed:
                save(folder / "passed.pt", snapshot)
                state["baseline"][name] = score["success"]
                state.update(index=i + 1, step=0, streak=0, best=None, status="passed")
            elif step >= maximum:
                state["status"] = "blocked"
            print(f"  {score} max_drop={drop:.3f} {state['status']}", flush=True)
        save(
            latest,
            dict(
                model=model.state_dict(),
                smoke=a.smoke,
                opt=opt.state_dict(),
                state=state,
            ),
        )
        flush()
        print(
            f"seed {seed} {name} [{step}/{maximum}] reward={r:.3f} replay={row['replay_n']}",
            flush=True,
        )
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path)
    p.add_argument("--init", type=Path, default=Path("feedback"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--arms", nargs="+", choices=["clean", "frame", "episode"])
    p.add_argument("--envs", type=int)
    p.add_argument("--updates", type=int)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--start-level")
    p.add_argument("--through-level")
    p.add_argument("--extra-updates", dest="extra", type=int, default=0)
    a = p.parse_args()
    c = (
        load(a.config)
        if a.config
        else dict(
            mode="mixed",
            envs=256,
            seeds=[901, 902, 903],
            horizon=300,
            epochs=4,
            batch=2048,
            actor_lr=3e-5,
            critic_lr=0.001,
            arms=["clean"],
            updates=60,
        )
    )
    for k in ("envs", "seeds", "arms", "updates"):
        if getattr(a, k) is not None:
            c[k] = getattr(a, k)
    try:
        validate(c)
    except (ValueError, KeyError, TypeError) as e:
        p.error(str(e))
    mixed = c["mode"] == "mixed"
    if mixed and (a.start_level or a.through_level or a.extra):
        p.error("Course options require curriculum config")
    if not mixed:
        names = [s["name"] for s in c["courses"]]
        if any(k and k not in names for k in [a.start_level, a.through_level]):
            p.error("Unknown course")
        a.start = names.index(a.start_level or names[0]) + 1
        a.stop = names.index(a.through_level or names[-1]) + 1
        if a.stop < a.start or not 0 <= a.extra <= 80000:
            p.error("Invalid course range or extra budget")
    if a.smoke:
        print(
            "SMOKE ONLY: shortened rollouts and bypassed promotion thresholds. Do not use as trained models."
        )
        c.update(envs=8, seeds=[c["seeds"][0]], horizon=12, epochs=1)
        if mixed:
            c["updates"] = 4
        else:
            c["validation"].update(every=1, n=3, steps=12, warmup=0, max_drop=1)
            for s in c["courses"]:
                if "large" in s:
                    s["large"].update(warmup_s=0, duration_s=0.24)
                s["training"].update(min_updates=1, max_updates=1)
                s["promotion"].update(consecutive=1, success_rate=0, rmse_m=1e6)
    torch.set_num_threads(1)
    cfg = dict(
        config=c,
        smoke=a.smoke,
        device=a.device,
        init=str(a.init),
        start=getattr(a, "start", 1),
    )
    if str(a.init) != "feedback":
        cfg["init_sha"] = hashlib.sha256(a.init.read_bytes()).hexdigest()
    cfg["code"] = {
        name: hashlib.sha256(
            Path(__file__).with_name(name + ".py").read_bytes()
        ).hexdigest()
        for name in (
            "train",
            "plant",
            "scene",
            "camera",
            "ppo",
            "config",
            "curriculum",
            "large",
        )
    }
    manifest = a.out / "manifest.json"
    if a.resume:
        if json.loads(manifest.read_text()) != cfg:
            p.error("Configuration mismatch")
    else:
        a.out.mkdir(parents=True)
        manifest.write_text(json.dumps(cfg, indent=2))
    if not mixed:
        results = [course_run(a, c, seed) for seed in c["seeds"]]
        if not all(results):
            raise SystemExit(2)
        return
    a.envs, a.seeds, a.updates, a.arms = [
        c[k] for k in ("envs", "seeds", "updates", "arms")
    ]
    horizon = c["horizon"]
    total = len(a.arms) * len(a.seeds) * a.updates
    done = 0
    for seed in a.seeds:
        for arm in a.arms:
            folder = a.out / f"{arm}_{seed}"
            folder.mkdir(exist_ok=True)
            latest = folder / "latest.pt"
            model, opt = initialize(a, c)
            log = []
            if latest.exists():
                ck = torch.load(latest, weights_only=True, map_location="cpu")
                model.load_state_dict(ck["model"])
                opt.load_state_dict(ck["opt"])
                log = ck["log"]
            else:
                save(
                    folder / "stage0.pt", dict(model=model.state_dict(), smoke=a.smoke)
                )
            done += len(log)
            for i in range(len(log), a.updates):
                key = 7000000 + seed * 10000 + i
                torch.manual_seed(key)
                env = CameraTraining(a.envs, a.device, key, horizon, FOLLOW, arm)
                batch, r, bad = collect(env, model, horizon)
                log.append(
                    dict(
                        step=i + 1,
                        decisions=(i + 1) * horizon * a.envs,
                        reward=r,
                        failures=bad,
                        **update(model, opt, batch, c),
                    )
                )
                if (i + 1) % (a.updates // 4) == 0:
                    save(
                        folder / f"stage{(i+1)*4//a.updates}.pt",
                        dict(model=model.state_dict(), smoke=a.smoke),
                    )
                save(
                    latest,
                    dict(
                        model=model.state_dict(),
                        smoke=a.smoke,
                        opt=opt.state_dict(),
                        log=log,
                    ),
                )
                write(folder / "train.csv", log)
                done += 1
                print(
                    f"[{done}/{total}] {arm} seed {seed} update {i+1}, reward {r:.3f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
