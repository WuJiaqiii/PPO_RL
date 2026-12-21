"""Controlled fine-tuning from one common Batch14 F1 best policy."""

import copy, math
from statistics import mean
import torch
from .ppo import collect, save
from .large import Wide
from .b15_env import course, ScalePolicy, Stream, Trials
from .evaluate import write

MODES = {
    "C0": "raw",
    "C1": "raw",
    "C2": "raw",
    "C3": "log",
    "C4": "rate",
    "C5": "multi",
    "C6": "raw",
    "C7": "raw",
    "C8": "multi",
    "plain": "raw",
    "fixed": "raw",
    "R0": "raw",
}


def build_model(tag, path, device):
    m = ScalePolicy(MODES[tag])
    ck = torch.load(path, map_location="cpu", weights_only=True)
    # Only the original 13-D feedback policies can be expanded implicitly.
    if "extra.weight" not in ck["model"]:
        if ck.get("feature", "raw") != "raw":
            raise ValueError(path)
        m.load_state_dict(
            dict(ck["model"], **{"extra.weight": torch.zeros_like(m.extra.weight)})
        )
    else:
        if ck["feature"] != m.feature:
            raise ValueError(path)
        m.load_state_dict(ck["model"])
    return m.to(device)


def optimize(m, teacher, opt, batch, c, anchor, mask):
    o, p, z, old, adv, ret = batch
    terms = []
    for _ in range(c["epochs"]):
        for ix in torch.randperm(len(o), device=o.device).split(c["batch"]):
            x = o[ix]
            dist = m.dist(x)
            ratio = (dist.log_prob(z[ix]).sum(1) - old[ix]).exp()
            actor = -torch.minimum(
                ratio * adv[ix], ratio.clamp(0.8, 1.2) * adv[ix]
            ).mean()
            value = (m.value(x, p[ix]) - ret[ix]).square().mean()
            pred = dist.mean.tanh()
            reg = x.new_zeros(())
            if anchor:
                delta = (pred - teacher(x).tanh()).square().mean(1)
                reg = anchor * (delta * mask[ix]).sum() / mask[ix].sum().clamp_min(1)
            if x.size(1) == 51:
                reg = (
                    reg
                    + c["consistency"]
                    * sum(
                        (m(alt).tanh() - pred.detach()).square().mean()
                        for alt in x[:, 17:].chunk(2, 1)
                    )
                    / 2
                )
            loss = actor + 0.5 * value + reg - 0.001 * dist.entropy().sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 0.5, error_if_nonfinite=True)
            opt.step()
            terms.append(torch.stack([actor, value, reg]).detach())
    return dict(zip(("actor", "value", "penalty"), torch.stack(terms).mean(0).tolist()))


@torch.no_grad()
def retention(m, c, base, device, seed, smoke):
    n = c["C"]["val_n"]
    h, w = (6, 2) if smoke else (600, 150)
    ids = torch.arange(8, device=device).repeat_interleave(n)
    e = Wide(base["courses"][:8], ids, device, seed, h, base["world"])
    s = Stream(e, m.feature)
    tol = torch.tensor(
        [q["promotion"]["tolerance_m"] for q in base["courses"][:8]], device=device
    )[ids]
    dead = torch.zeros_like(ids, dtype=torch.bool)
    hits = torch.zeros_like(ids)
    sq = torch.zeros_like(e.err)
    for i in range(h):
        _, _, bad, _ = s.transition(m(s.obs).tanh())
        dead |= bad
        if i >= w:
            hits += (~dead) & (e.err < tol) & ((e.box[:, :2] - 0.5).norm(dim=1) < 0.1)
            sq += torch.where(dead, 2.0, e.err).square()
    rates = ((~dead) & (10 * hits >= 9 * (h - w))).float().view(8, n).mean(1)
    return [
        dict(course=f"C{i+1:02}", success=a, rmse_m=b)
        for i, (a, b) in enumerate(
            zip(rates.tolist(), (sq.view(8, n).mean(1) / (h - w)).sqrt().tolist())
        )
    ]


@torch.no_grad()
def validate(m, c, base, device, smoke):
    old = retention(m, c, base, device, 345001, smoke)
    # Separate development tasks, never select checkpoints on test seeds.
    rows = [
        dict(route=r, profile=p)
        for r in ("line", "tour", "circle")
        for p in ("clean", "plus", "minus")
    ]
    h, w = (8, 2) if smoke else (2500, 1500)
    e = Trials(c, base, rows, c["C"]["val_n"], 345002, device, h)
    s = Stream(e, m.feature)
    dead = torch.zeros_like(e.visible)
    errors = torch.zeros_like(e.err)
    hits = torch.zeros_like(e.err)
    for i in range(h):
        _, _, bad, _ = s.transition(m(s.obs).tanh())
        dead |= bad
        if i >= w:
            errors += torch.where(dead, 20.0, e.err)
            hits += (
                (~dead)
                & (e.err < c["tolerance"])
                & ((e.box[:, :2] - 0.5).norm(dim=1) < 0.1)
            )
    quality = float((hits - 0.02 * errors).mean() / (h - w))
    if not math.isfinite(quality):
        raise FloatingPointError("validation")
    return old, quality + mean(r["success"] for r in old)


def train(folder, tag, source, seed, c, base, device, smoke):
    folder.mkdir(parents=True, exist_ok=True)
    q = c["C"]
    m = build_model(tag, source, device)
    teacher = copy.deepcopy(m).requires_grad_(False)
    opt = torch.optim.Adam(
        [
            {
                "params": [
                    p for k, p in m.named_parameters() if not k.startswith("critic.")
                ],
                "lr": q["actor_lr"],
            },
            {"params": m.critic.parameters(), "lr": q["critic_lr"]},
        ]
    )
    schedule = [(j, r) for j, r in enumerate(q["stages"]) for _ in range(r["updates"])]
    path = folder / "state.pt"
    if path.exists():
        state = torch.load(path, map_location=device, weights_only=True)
        m.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
    else:
        old, score = validate(m, c, base, device, smoke)
        state = dict(
            step=0,
            history=[],
            validation=[dict(step=0, **r) for r in old],
            best=score,
            best_step=0,
            best_model=copy.deepcopy(m.state_dict()),
            drop=0.0,
        )
    for i in range(state["step"], len(schedule)):
        stage, spec = schedule[i]
        key = seed * 10000 + i
        torch.manual_seed(key)
        n = q["envs"]
        past = round(n * q["replay"])
        ids = torch.full((n,), 8, device=device)
        ids[:past] = torch.randint(8, (past,), device=device)
        now = course(
            c, base, spec["routes"], spec["depth"], spec["cruise"], c["duration"] * 50
        )
        if tag in ("C2", "C8"):
            now["bbox"] = dict(mode="episode", bias=q["bias"], jitter=0.0)
        e = Wide(
            base["courses"][:8] + [now],
            ids,
            device,
            key,
            q["horizon"],
            base["world"],
            windows=True,
        )
        stream = Stream(e, m.feature, tag in ("C6", "C8"))
        batch, reward, fail = collect(stream, m, q["horizon"])
        anchor = q["anchor"] if tag == "fixed" else 0.0
        if tag in ("C7", "C8"):
            anchor = q["anchor"] * min(4.0, 1 + state["drop"] / 0.1)
        stats = optimize(
            m, teacher, opt, batch, q, anchor, (ids < 8).repeat(q["horizon"])
        )
        step = i + 1
        score = None
        if (
            step % q["every"] == 0
            or step == len(schedule)
            or schedule[step][0] != stage
        ):
            old, score = validate(m, c, base, device, smoke)
            state["drop"] = max(
                [0.0]
                + [
                    a["success"] - r["success"]
                    for a, r in zip(state["validation"][:8], old)
                ]
            )
            state["validation"].extend(dict(step=step, **r) for r in old)
            if score > state["best"]:
                state.update(
                    best=score, best_step=step, best_model=copy.deepcopy(m.state_dict())
                )
        state["history"].append(
            dict(
                step=step,
                stage=stage + 1,
                reward=reward,
                failures=fail,
                anchor=anchor,
                score=score,
                **stats,
            )
        )
        state.update(model=m.state_dict(), opt=opt.state_dict(), step=step)
        save(path, state)
        print(
            f'{seed} {tag} {step}/{len(schedule)} reward={reward:.3f} best={state["best_step"]}',
            flush=True,
        )
    write(folder / "train.csv", state["history"])
    write(folder / "validation.csv", state["validation"])
    for label, key, step in [
        ("best", "best_model", "best_step"),
        ("last", "model", "step"),
    ]:
        save(
            folder / (label + ".pt"),
            dict(model=state[key], step=state[step], feature=m.feature, arm=tag),
        )
