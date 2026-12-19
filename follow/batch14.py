"""Batch14. R = update dose, P = preservation, F = initialization and learning."""

import argparse, copy, csv, hashlib, json, math
from pathlib import Path
from statistics import mean
import torch
from .ablate import optimize, measure, rank
from .config import load, validate, integer, between
from .curriculum import sample
from .evaluate import write
from .features import Temporal, Residual, restore
from .ppo import Policy, collect, save

GROUPS = {k: [f"{k}{i}" for i in range(n)] for k, n in (("R", 8), ("P", 6), ("F", 7))}
RECIPES = {
    "R1": (1, None),
    "R2": (1, None),
    "R3": (2, None),
    "R4": (4, None),
    "R5": (1, 8192),
    "R6": (2, 8192),
    "R7": (4, 2048),
}
CANDIDATES = list(RECIPES)[1:]


def plan(tag, choice, c):
    recipe = {
        "R0": "freeze",
        "F0": "freeze",
        "F1": "R7",
        "F2": "R1",
        "F3": "R2",
        "F4": "R7",
        "F5": "R7",
        "F6": "R1",
    }.get(tag, choice if tag.startswith("P") else tag)
    epochs, batch = RECIPES.get(recipe, (0, None))
    size = c["envs"] * c["horizon"]
    return dict(
        recipe=recipe,
        batch=batch or size,
        epochs=epochs,
        ordered_full=True,
        steps=epochs * math.ceil(size / (batch or size)),
    )


def check(c):
    keys = "envs horizon updates every val_n val_steps warmup patience".split()
    fields = "seeds course_updates actor_lr critic_lr replay anchor_weight max_drop lr_decay".split()
    if set(c) != set(keys + fields) or not all(integer(c[k]) for k in keys):
        raise ValueError("Invalid fields or sizes")
    if not (
        len(c["course_updates"]) == 8
        and all(integer(v) for v in c["course_updates"])
        and c["warmup"] < c["val_steps"]
    ):
        raise ValueError("Invalid schedule")
    if not (
        c["seeds"]
        and all(integer(s) for s in c["seeds"])
        and len(set(c["seeds"])) == len(c["seeds"])
    ):
        raise ValueError("Invalid seeds")
    if not (
        all(between(c[k], 1e-10, 1) for k in ("actor_lr", "critic_lr", "lr_decay"))
        and between(c["anchor_weight"], 0, 1000)
        and between(c["max_drop"], 0, 1)
        and between(c["replay"], 0, 1)
        and 0 < round(c["envs"] * c["replay"]) < c["envs"]
    ):
        raise ValueError("Invalid hyperparameters")


def stage(c, tag, step):
    if not tag.startswith("F"):
        return 7
    for i, budget in enumerate(c["course_updates"]):
        if step <= budget:
            return i
        step -= budget
    raise ValueError("Beyond schedule")


def compatible(saved, current):
    """Permit only the pinned d6943bc -> raw-feature hotfix transition."""
    if saved == current:
        return True
    path = Path(__file__).resolve().parents[1] / "configs/ablation/b14_resume.json"
    if not path.is_file():
        return False
    patch = json.loads(path.read_text())
    code = saved.get("code", {})
    for name, pair in patch.items():
        if code.get(name) != pair["before"] or current["code"].get(name) != pair["after"]:
            return False
    expected = {**code, **{name: pair["after"] for name, pair in patch.items()}}
    return dict(saved, code=expected) == current


def start_model(tag, seed, init):
    torch.manual_seed(seed)
    if tag.startswith("F"):
        return Policy("scratch" if tag in ("F5", "F6") else "feedback")
    model = restore(init)
    if tag == "P3":
        model.linear.requires_grad_(False)
    if tag == "P4":
        fixed = Residual()
        fixed.load_state_dict({**fixed.state_dict(), **model.state_dict()})
        model = fixed
    return model


def adapt(c, drop):
    return c["anchor_weight"] * min(4.0, 1 + drop / max(0.01, c["max_drop"]))


def dump(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def run(folder, tag, seed, source, c, courses, device, choice, signature):
    folder.mkdir(parents=True, exist_ok=True)
    statefile = folder / "state.pt"
    cfg = {**c, **plan(tag, choice, c)}
    signature = dict(signature, tag=tag, recipe=cfg["recipe"])
    limit = (
        0
        if not cfg["steps"]
        else sum(c["course_updates"]) if tag.startswith("F") else c["updates"]
    )
    m = start_model(tag, seed, source).to(device)
    teacher = copy.deepcopy(m).eval().requires_grad_(False)
    opt = torch.optim.Adam(
        [
            dict(
                params=[
                    v
                    for k, v in m.named_parameters()
                    if not k.startswith("critic.") and v.requires_grad
                ],
                lr=c["actor_lr"],
            ),
            dict(params=m.critic.parameters(), lr=c["critic_lr"]),
        ]
    )

    def snap(step):
        return dict(
            model=copy.deepcopy(m.state_dict()),
            opt=copy.deepcopy(opt.state_dict()),
            step=step,
            residual=tag == "P4",
            arm=tag,
            seed=seed,
            smoke=signature["check"],
        )

    def resume(ck):
        m.load_state_dict(ck["model"])
        opt.load_state_dict(copy.deepcopy(ck["opt"]))

    if statefile.exists():
        state = torch.load(statefile, map_location="cpu", weights_only=True)
        if not compatible(state["signature"], signature):
            raise ValueError(f"{folder}: incompatible run, change OUT")
        resume(state["current"])
        if tag == "F4":
            teacher.load_state_dict(state["teacher"])
    else:
        if any(folder.iterdir()):
            raise ValueError(f"Missing state in {folder}")
        state = dict(
            signature=signature,
            checks=[],
            logs=[],
            stale=0,
            rollbacks=0,
            weight=c["anchor_weight"],
            applied=0,
        )
    first = state["current"]["step"] + 1 if state["checks"] else 0
    for step in range(first, limit + 1):
        i = stage(c, tag, step)
        if step:
            if tag == "F4" and i != stage(c, tag, step - 1):
                teacher.load_state_dict(m.state_dict())
            key = 1000000000 + seed * 1000000 + i * 100000 + step
            torch.manual_seed(key)
            env = sample(
                dict(courses=courses, envs=c["envs"], horizon=c["horizon"]),
                i,
                c["replay"],
                device,
                key,
            )
            batch, r, bad = collect(env, m, c["horizon"])
            history = (env.ids < i).repeat(c["horizon"])
            method = (
                "a2c"
                if cfg["recipe"] == "R1"
                else "anchor" if tag in ("P1", "P2", "P5", "F4") else "ppo"
            )
            metrics = optimize(
                m,
                teacher,
                opt,
                batch,
                dict(cfg, anchor_weight=state["weight"]),
                method,
                history,
            )
            if metrics["gradient_steps"] != cfg["steps"]:
                raise RuntimeError("Budget mismatch")
            with torch.no_grad():
                ratio = (m.dist(batch[0]).log_prob(batch[2]).sum(1) - batch[3]).exp()
                clip = float(((ratio - 1).abs() > 0.2).float().mean())
            state["applied"] = step
            state["logs"].append(
                dict(
                    step=step,
                    course=courses[i]["name"],
                    recipe=cfg["recipe"],
                    samples=step * len(batch[0]),
                    total_grad_steps=step * cfg["steps"],
                    lr=opt.param_groups[0]["lr"],
                    anchor=state["weight"] if method == "anchor" else 0,
                    reward=r,
                    failures=bad,
                    post_clip_fraction=clip,
                    **metrics,
                )
            )
        if (
            step % c["every"] == 0
            or step == limit
            or (step and i != stage(c, tag, step + 1))
        ):
            rows = measure(m, c, courses, device, 99100001)
            if not step:
                state["base"] = rows
            drop, score = rank(rows, state["base"], c)
            if tag.startswith("F"):
                score[0] = True
            if tag == "P2":
                state["weight"] = adapt(c, drop)
            rollback = False
            if not step or score > state["rank"]:
                state.update(best=snap(step), rank=score, stale=0)
            else:
                state["stale"] += 1
                if tag == "P5" and state["stale"] >= c["patience"]:
                    lr = opt.param_groups[0]["lr"] * c["lr_decay"]
                    resume(state["best"])
                    opt.param_groups[0]["lr"] = lr
                    state.update(
                        stale=0,
                        applied=state["best"]["step"],
                        rollbacks=state["rollbacks"] + 1,
                    )
                    rollback = True
            state["checks"].extend(
                dict(
                    step=step,
                    training=courses[i]["name"],
                    drop=drop,
                    rollback=rollback,
                    **row,
                )
                for row in rows
            )
            state["final_rank"] = score
            print(
                f"{seed} {tag} [{step}/{limit}] C08={rows[-1]['success']:.3f} mean={score[1]:.3f} drop={drop:.3f} best={state['best']['step']} rollback={rollback}",
                flush=True,
            )
        state["current"] = snap(step)
        if tag == "F4":
            state["teacher"] = copy.deepcopy(teacher.state_dict())
        save(statefile, state)
        if step:
            write(folder / "train.csv", state["logs"])
        write(folder / "validation.csv", state["checks"])
    if "test" not in state:
        state["test"] = []
        for label, key in (("best", "best"), ("last", "current")):
            ck = state[key]
            resume(ck)
            for row in measure(m, c, courses, device, 99211203):
                state["test"].append(
                    dict(
                        seed=seed,
                        arm=tag,
                        checkpoint=label,
                        step=ck["step"],
                        source_step=ck["step"] if label == "best" else state["applied"],
                        rollbacks=state["rollbacks"],
                        **row,
                    )
                )
        save(statefile, state)
    for label, key in (("best", "best"), ("last", "current")):
        save(
            folder / (label + ".pt"),
            {k: v for k, v in state[key].items() if k != "opt"},
        )
    write(folder / "heldout.csv", state["test"])
    dump(folder / "validation_rank.json", state["final_rank"])


def select(root, seeds):
    scores = {}
    for tag in CANDIDATES:
        values = []
        for seed in seeds:
            f = root / f"seed_{seed}" / tag / "validation_rank.json"
            if not f.exists():
                raise ValueError(
                    f"Missing {f}. Complete R2-R7 first or specify --recipe."
                )
            values.append(json.loads(f.read_text()))
        scores[tag] = [
            sum(int(v[0]) for v in values),
            mean(v[1] for v in values),
            mean(v[2] for v in values),
        ]
    chosen = max(scores, key=scores.get)
    return chosen, scores


def summarize(root):
    rows = []
    for file in sorted(root.glob("seed_*/*/heldout.csv")):
        with file.open() as f:
            rows.extend(csv.DictReader(f))
    if not rows:
        return
    write(root / "heldout.csv", rows)
    summary = []
    for seed, tag, ck in sorted({(r["seed"], r["arm"], r["checkpoint"]) for r in rows}):
        group = [
            r for r in rows if (r["seed"], r["arm"], r["checkpoint"]) == (seed, tag, ck)
        ]
        task = next(r for r in group if r["course"] == "C08")
        old = [float(r["success"]) for r in group if r["course"] != "C08"]
        summary.append(
            dict(
                seed=seed,
                arm=tag,
                checkpoint=ck,
                step=task["step"],
                source_step=task["source_step"],
                rollbacks=task["rollbacks"],
                c08_success=task["success"],
                c08_rmse=task["rmse"],
                history_success=mean(old),
                worst_history=min(old),
                mean_rmse=mean(float(r["rmse"]) for r in group),
            )
        )
    write(root / "summary.csv", summary)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/ablation/b14.yaml"))
    p.add_argument("--source", type=Path, default=Path("runs/b12"))
    p.add_argument("--out", type=Path, default=Path("runs/b14"))
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--recipe", choices=CANDIDATES)
    p.add_argument("--check", action="store_true")
    pick = p.add_mutually_exclusive_group()
    pick.add_argument("--group", choices=list(GROUPS) + ["all"], default="all")
    pick.add_argument("--arms", choices=sum(GROUPS.values(), []), nargs="+")
    a = p.parse_args()
    c = load(Path("configs/ablation/b14_check.yaml") if a.check else a.config)
    if a.seeds:
        c["seeds"] = a.seeds
    check(c)
    curriculum = load("configs/training/curriculum.yaml")
    validate(curriculum)
    courses = curriculum["courses"]
    if len(courses) != 8:
        p.error("Expected C01-C08")
    tags = a.arms or (sum(GROUPS.values(), []) if a.group == "all" else GROUPS[a.group])
    if len(tags) != len(set(tags)):
        p.error("Duplicate arms")
    torch.set_num_threads(1)
    sources = {}
    if any(t[0] != "F" for t in tags):
        for seed in c["seeds"]:
            f = a.source / f"seed_{seed}/C07/passed.pt"
            if not f.is_file():
                p.error(f"Missing {f}. Check --source or --seeds")
            init = torch.load(f, map_location="cpu", weights_only=True)
            if (
                init.get("smoke")
                or init.get("course") != "C07"
                or init.get("feature", "raw") != "raw"
            ):
                p.error(f"Expected a formal C07 checkpoint at {f}")
            sources[seed] = (init, hashlib.sha256(f.read_bytes()).hexdigest())
    sig = dict(
        params={k: v for k, v in c.items() if k != "seeds"},
        device=a.device,
        check=a.check,
        courses=courses,
        code={
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in Path(__file__).parent.glob("*.py")
        },
    )
    root = a.out
    root.mkdir(parents=True, exist_ok=True)
    meta = root / "manifest.json"
    if meta.exists():
        if not compatible(json.loads(meta.read_text()), sig):
            p.error("Code/config mismatch. Use new OUT")
    elif any(root.iterdir()):
        p.error("Nonempty output without Batch14 manifest")
    else:
        dump(meta, sig)
    for seed, (_, sha) in sources.items():
        f = root / f"source_{seed}.json"
        if f.exists() and json.loads(f.read_text()) != sha:
            p.error("C07 checkpoint changed")
        dump(f, sha)
    total = len(tags) * len(c["seeds"])
    done = 0
    for family in GROUPS:
        arms = [t for t in tags if t.startswith(family)]
        if not arms:
            continue
        choice = None
        if family == "P":
            target = root / "selection.json"
            if target.exists():
                choice = json.loads(target.read_text())["recipe"]
                if a.recipe and choice != a.recipe:
                    p.error("Recipe locked. Use a different OUT")
            else:
                choice, scores = (
                    (a.recipe, {}) if a.recipe else select(root, c["seeds"])
                )
                dump(target, dict(recipe=choice, validation=scores, seeds=c["seeds"]))
            print("P group uses", choice, flush=True)
        for seed in c["seeds"]:
            init, sha = sources[seed] if family != "F" else (None, None)
            for tag in arms:
                print(f"[{done+1}/{total}] seed={seed} {tag}", flush=True)
                run(
                    root / f"seed_{seed}" / tag,
                    tag,
                    seed,
                    init,
                    c,
                    courses,
                    a.device,
                    choice,
                    dict(sig, seed=seed, sha=sha),
                )
                summarize(root)
                done += 1


if __name__ == "__main__":
    main()
