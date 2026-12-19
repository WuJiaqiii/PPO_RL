"""Independent C08 fine-tuning experiments, one fixed C07 checkpoint per training seed."""

import argparse, copy, hashlib, json, math
from pathlib import Path
import torch
from .config import load, validate, integer, between
from .curriculum import Lessons, sample
from .features import History, Rollout, Temporal, restore
from .ppo import collect, save
from .evaluate import write

GROUPS = {
    "base": ["frozen", "ppo"],
    "stability": ["low_lr", "anchor", "equilibrium", "rollback"],
    "history": ["lag", "delta"],
    "scale": ["ema", "scale", "consistency"],
    "algorithm": ["a2c"],
}
ARMS = sum(GROUPS.values(), [])


def verify(c):
    ints = "updates every envs horizon epochs batch val_n val_steps warmup patience".split()
    weights = (
        "actor_lr critic_lr anchor_weight equilibrium_weight consistency_weight".split()
    )
    if set(c) != set(ints + weights + "seeds arms max_drop replay lr_decay".split()):
        raise ValueError("Missing or unknown ablation settings")
    if not all(integer(c[k]) for k in ints) or not all(
        between(c[k], 1e-10, 1000) for k in weights
    ):
        raise ValueError("Invalid budget/weights")
    if not (
        0 < c["warmup"] < c["val_steps"]
        and 0 < c["lr_decay"] < 1
        and 0 <= c["max_drop"] < 1
        and 0 < round(c["replay"] * c["envs"]) < c["envs"]
    ):
        raise ValueError("Invalid schedule")
    if (
        not c["arms"]
        or not set(c["arms"]) <= set(ARMS)
        or len(set(c["arms"])) != len(c["arms"])
    ):
        raise ValueError("Invalid arms")
    if (
        not c["seeds"]
        or not all(integer(s) for s in c["seeds"])
        or len(set(c["seeds"])) != len(c["seeds"])
    ):
        raise ValueError("Invalid seeds")


def perturbed(obs, gain):
    # A common multiplicative width/height gain leaves cx,cy unchanged.
    depth = (2 - obs[:, :1]) / gain
    return torch.cat([2 - depth, obs[:, 1:3] / gain, obs[:, 3:]], 1)


def optimize(m, ref, opt, batch, c, arm, history):
    o, p, z, old, adv, ret = batch
    a2c = arm == "a2c"
    stats = []
    n = len(o)
    for _ in range(1 if a2c else c["epochs"]):
        chunks = (
            [torch.arange(n, device=o.device)]
            if a2c or (c.get("ordered_full", False) and c["batch"] >= n)
            else torch.randperm(n, device=o.device).split(c["batch"])
        )
        for ix in chunks:
            x = o[ix]
            dist = m.dist(x)
            lp = dist.log_prob(z[ix]).sum(1)
            if a2c:
                policy = -(lp * adv[ix]).mean()
            else:
                ratio = (lp - old[ix]).exp()
                policy = -torch.minimum(
                    ratio * adv[ix], ratio.clamp(0.8, 1.2) * adv[ix]
                ).mean()
            value = (m.value(x, p[ix]) - ret[ix]).square().mean()
            reg = x.new_zeros(())
            if arm == "anchor":
                # Anchor only previous-course observations. Labels are from the frozen C07 policy.
                mask = history[ix]
                diff = (dist.mean.tanh() - ref(x).tanh()).square().mean(1)
                reg = c["anchor_weight"] * (diff * mask).sum() / mask.sum().clamp_min(1)
            elif arm == "equilibrium":
                reg = (
                    c["equilibrium_weight"]
                    * m(x.new_zeros(1, 13)).tanh().square().mean()
                )
            elif arm == "consistency":
                # Training-only paired augmentation on C08. No ground-truth position input.
                target = dist.mean.detach().tanh()
                penalty = (
                    sum(
                        (m(perturbed(x, g)).tanh() - target).square().mean(1)
                        for g in (0.9, 1.1)
                    )
                    / 2
                )
                mask = ~history[ix]
                reg = (
                    c["consistency_weight"]
                    * (penalty * mask).sum()
                    / mask.sum().clamp_min(1)
                )
            loss = policy + 0.5 * value - 0.001 * dist.entropy().sum(1).mean() + reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 0.5, error_if_nonfinite=True)
            opt.step()
            stats.append(torch.stack([policy, value, reg]).detach())
    with torch.no_grad():
        logratio = m.dist(o).log_prob(z).sum(1) - old
        pred = m.value(o, p)
        ev = 1 - (ret - pred).var(unbiased=False) / ret.var(unbiased=False).clamp_min(
            1e-8
        )
        shift = (m(o).tanh() - ref(o[:, :13]).tanh()).square().mean().sqrt()
        metrics = dict(
            zip(
                ["policy_loss", "value_mse", "regularizer"],
                torch.stack(stats).mean(0).tolist(),
            )
        )
        metrics.update(
            kl=float((logratio.exp() - 1 - logratio).mean()),
            explained_variance=float(ev),
            action_shift=float(shift),
            gradient_steps=len(stats),
        )
        if not all(math.isfinite(v) for v in metrics.values()):
            raise FloatingPointError(metrics)
        return metrics


@torch.no_grad()
def measure(m, c, courses, device, key):
    n, h, w = c["val_n"], c["val_steps"], c["warmup"]
    ids = torch.arange(8, device=device).repeat_interleave(n)
    e = Lessons(courses, ids, device, key, h)
    tol = torch.tensor([a["promotion"]["tolerance_m"] for a in courses], device=device)[
        ids
    ]
    # Plain Policy (Batch14 F0-F6) takes the unmodified 13-D observation.
    hist = History(getattr(m, "feature", "raw"))
    obs = e.observe()
    dead = torch.zeros_like(ids, dtype=torch.bool)
    hits = torch.zeros_like(ids)
    sq = torch.zeros_like(tol)
    xyz = torch.zeros_like(e.u.pos)
    count = torch.zeros_like(ids)
    for t in range(h):
        obs, _, bad, _ = e.transition(m(hist.step(obs)).tanh())
        dead |= bad
        if t >= w:
            hits += (~dead) & (e.err < tol) & ((e.box[:, :2] - 0.5).norm(dim=1) < 0.1)
            sq += torch.where(dead, 2.0, e.err).square()
            xyz += torch.where(dead[:, None], 0.0, e.u.pos - e.ref)
            count += ~dead
    passed = ((~dead) & (hits * 10 >= 9 * (h - w))).float()
    summary = torch.stack([passed, sq / (h - w), dead.float()], 1).view(8, n, 3).mean(1)
    bias = xyz.view(8, n, 3).sum(1) / count.view(8, n).sum(1, keepdim=True).clamp_min(1)
    data = torch.cat([summary, bias], 1)
    if not torch.isfinite(data).all():
        raise FloatingPointError("Invalid validation")
    return [
        dict(course=f"C{i+1:02}", success=s, rmse=q**0.5, exit=f, dx=x, dy=y, dz=z)
        for i, (s, q, f, x, y, z) in enumerate(data.tolist())
    ]


def rank(rows, base, c):
    drop = max(
        [0.0] + [a["success"] - b["success"] for a, b in zip(base[:7], rows[:7])]
    )
    mse = sum(r["rmse"] ** 2 for r in rows) / 8
    return drop, [
        drop <= c["max_drop"] + 1e-7,
        sum(r["success"] for r in rows) / 8,
        -mse,
    ]


def run(root, arm, seed, init, c, courses, device, signature):
    root.mkdir(parents=True, exist_ok=True)
    last = root / "state.pt"
    torch.manual_seed(seed)
    ref = restore(init).to(device).requires_grad_(False).eval()
    feature = arm if arm in ("lag", "delta", "ema") else "raw"
    model = Temporal(feature)
    model.load_state_dict({**model.state_dict(), **ref.state_dict()})
    model.to(device)
    lr = c["actor_lr"] / (3 if arm == "low_lr" else 1)
    opt = torch.optim.Adam(
        [
            dict(
                params=[
                    v
                    for k, v in model.named_parameters()
                    if not k.startswith("critic.")
                ],
                lr=lr,
            ),
            dict(params=model.critic.parameters(), lr=c["critic_lr"]),
        ]
    )

    def snap(step):
        return dict(
            model=copy.deepcopy(model.state_dict()),
            feature=feature,
            arm=arm,
            seed=seed,
            step=step,
            opt=copy.deepcopy(opt.state_dict()),
        )

    def resume(ck):
        model.load_state_dict(ck["model"])
        opt.load_state_dict(copy.deepcopy(ck["opt"]))

    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError(
                f"{root}: changed config, weights or code. Choose a new output directory."
            )
        resume(state["current"])
    else:
        if any(root.iterdir()):
            raise ValueError(f"No state in non-empty {root}")
        state = dict(
            signature=signature,
            current=snap(0),
            logs=[],
            checks=[],
            stale=0,
            rollbacks=0,
        )
    training = dict(
        courses=copy.deepcopy(courses), envs=c["envs"], horizon=c["horizon"]
    )
    if arm == "scale":
        training["courses"][-1]["bbox"]["bias"] = 0.20
    limit = 0 if arm == "frozen" else c["updates"]
    start = state["current"]["step"] + 1 if state["checks"] else 0
    for step in range(start, limit + 1):
        if step:
            key = 1000000000 + seed * 1000000 + 700000 + step
            torch.manual_seed(key)
            env = sample(training, 7, c["replay"], device, key)
            batch, r, bad = collect(Rollout(env, feature), model, c["horizon"])
            history = (env.ids < 7).repeat(c["horizon"])
            metrics = optimize(model, ref, opt, batch, c, arm, history)
            state["logs"].append(
                dict(
                    step=step,
                    reward=r,
                    failures=bad,
                    lr=opt.param_groups[0]["lr"],
                    **metrics,
                )
            )
        if step % c["every"] == 0 or step == limit:
            rows = measure(model, c, courses, device, 99100001)
            if step == 0:
                state["base"] = rows
            drop, score = rank(rows, state["base"], c)
            zero = (
                model(
                    torch.zeros(
                        1, 16 if feature in ("lag", "delta") else 13, device=device
                    )
                )
                .tanh()
                .detach()
                .flatten()
                .tolist()
            )
            rollback = False
            if not step or score > state["rank"]:
                state.update(rank=score, best=snap(step), stale=0)
            else:
                state["stale"] += 1
                if arm == "rollback" and state["stale"] >= c["patience"]:
                    new_lr = opt.param_groups[0]["lr"] * c["lr_decay"]
                    resume(state["best"])
                    opt.param_groups[0]["lr"] = new_lr
                    state["stale"] = 0
                    state["rollbacks"] += 1
                    rollback = True
            state["checks"].extend(
                dict(
                    step=step,
                    drop=drop,
                    rollback=rollback,
                    **dict(
                        zip(
                            ["zero_thrust", "zero_roll", "zero_pitch", "zero_yaw"], zero
                        )
                    ),
                    **row,
                )
                for row in rows
            )
            print(
                f"{seed} {arm} {step}/{limit} C08={rows[-1]['success']:.3f} rmse={rows[-1]['rmse']:.3f} drop={drop:.3f} best={state['best']['step']} rollback={rollback}",
                flush=True,
            )
        state["current"] = snap(step)
        save(last, state)
        if step:
            write(root / "train.csv", state["logs"])
        write(root / "validation.csv", state["checks"])
    for name in ("best", "current"):
        ck = state[name]
        save(
            root / ("best.pt" if name == "best" else "last.pt"),
            {k: v for k, v in ck.items() if k != "opt"},
        )
    if "test" not in state:
        state["test"] = []
        for name in ("best", "current"):
            ck = state[name]
            resume(ck)
            rows = measure(model, c, courses, device, 99211203)
            state["test"].extend(
                dict(
                    seed=seed,
                    arm=arm,
                    checkpoint="last" if name == "current" else name,
                    step=ck["step"],
                    rollbacks=state["rollbacks"],
                    **r,
                )
                for r in rows
            )
        save(last, state)
    write(root / "heldout.csv", state["test"])
    return state["test"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, default=Path("configs/ablation/b13.yaml"))
    p.add_argument("--source", type=Path, default=Path("runs/b12"))
    p.add_argument("--out", type=Path, default=Path("runs/b13"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--seeds", type=int, nargs="+")
    pick = p.add_mutually_exclusive_group()
    pick.add_argument("--arms", choices=ARMS, nargs="+")
    pick.add_argument("--group", choices=list(GROUPS))
    p.add_argument("--updates", type=int)
    a = p.parse_args()
    c = load(a.config)
    if a.updates is not None:
        c["updates"] = a.updates
    if a.seeds:
        c["seeds"] = a.seeds
    if a.arms:
        c["arms"] = a.arms
    if a.group:
        c["arms"] = list(dict.fromkeys(GROUPS["base"] + GROUPS[a.group]))
    verify(c)
    curriculum = load(Path("configs/training/curriculum.yaml"))
    validate(curriculum)
    courses = curriculum["courses"]
    if len(courses) != 8:
        p.error("Expected C01-C08")
    sources = {seed: a.source / f"seed_{seed}/C07/passed.pt" for seed in c["seeds"]}
    for seed, path in sources.items():
        if not path.is_file():
            p.error(f"Missing {path}. Use --source or --seeds.")
    torch.set_num_threads(1)
    a.out.mkdir(exist_ok=True, parents=True)
    code = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(__file__).parent.glob("*.py")
    }
    # Selections can expand between invocations without invalidating completed jobs.
    params = {k: v for k, v in c.items() if k not in ("arms", "seeds")}
    for seed, path in sources.items():
        init = torch.load(path, map_location="cpu", weights_only=True)
        if (
            init.get("smoke")
            or init.get("course") != "C07"
            or init.get("feature", "raw") != "raw"
        ):
            p.error(f"Expected formal C07 weights: {path}")
        sig = dict(
            code=code,
            params=params,
            courses=courses,
            device=a.device,
            seed=seed,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        parent = a.out / f"seed_{seed}"
        parent.mkdir(exist_ok=True)
        manifest = parent / "manifest.json"
        if manifest.exists() and json.loads(manifest.read_text()) != sig:
            p.error(f"Changed run at {parent}, use new --out")
        manifest.write_text(json.dumps(sig, indent=2))
        for arm in c["arms"]:
            run(parent / arm, arm, seed, init, c, courses, a.device, dict(sig, arm=arm))
            import csv

            rows = []
            for f in sorted(a.out.glob("seed_*/*/heldout.csv")):
                with f.open() as stream:
                    rows.extend(csv.DictReader(stream))
            write(a.out / "heldout.csv", rows)
            summary = []
            for s, tag, ck in sorted(
                {(r["seed"], r["arm"], r["checkpoint"]) for r in rows}
            ):
                subset = [
                    r
                    for r in rows
                    if (r["seed"], r["arm"], r["checkpoint"]) == (s, tag, ck)
                ]
                last = next(r for r in subset if r["course"] == "C08")
                old = [r for r in subset if r["course"] != "C08"]
                summary.append(
                    dict(
                        seed=s,
                        arm=tag,
                        checkpoint=ck,
                        step=last["step"],
                        rollbacks=last["rollbacks"],
                        c08_success=last["success"],
                        c08_rmse=last["rmse"],
                        history_success=sum(float(r["success"]) for r in old) / 7,
                        worst_history=min(float(r["success"]) for r in old),
                        mean_rmse=sum(float(r["rmse"]) for r in subset) / 8,
                    )
                )
            write(a.out / "summary.csv", summary)


if __name__ == "__main__":
    main()
