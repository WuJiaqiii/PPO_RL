"""Optional bounded PPO residual. One atomic checkpoint per continuous rollout."""

import copy
import math
from statistics import mean
import torch
from follow.batch18.runner import Learner
from follow.batch18.control import Residual
from follow.ppo import save
from follow.evaluate import write
from .scene import LongCampaign, Flight
from .evaluate import evaluate


def plan(fit):
    return [
        (i, stage["depths"])
        for i, stage in enumerate(fit["stages"], 1)
        for _ in range(stage["rounds"])
    ]


def rank(q):
    return q["complete"], q["success"], q["score"], q["acquired"], -q["entry_cost"]


def train(folder, c, base, device):
    folder.mkdir(exist_ok=True, parents=True)
    p = c["long_range"]
    fit = p["fit"]
    torch.manual_seed(fit["seed"])
    learner = Learner(c, device)
    schedule = plan(fit)
    path = folder / "state.pt"

    def validate(step):
        rows = evaluate(
            c, base, {"validation": learner.m}, fit["validation_seed"], device, True
        )
        suffix = str(p["windows_s"][0])
        return dict(
            step=step,
            acquired=mean(r["acquired"] for r in rows),
            entry_cost=mean(r["acquired_s"] or p["acquire_s"] for r in rows),
            **{
                k: mean(r[k + "_" + suffix] for r in rows)
                for k in ("complete", "success", "score")
            },
        )

    if path.exists():
        ck = torch.load(path, map_location=device, weights_only=True)
        learner.restore(ck["learner"])
        state = ck["state"]
        del ck
        # Repair reports if the last run stopped just after an atomic save.
        if state["log"]:
            write(folder / "training.csv", state["log"])
        write(folder / "selection.csv", state["selection"])
    else:
        initial = validate(0)
        state = dict(
            round=0,
            log=[],
            selection=[initial],
            best=initial,
            weights=copy.deepcopy(learner.m.state_dict()),
        )
        save(path, dict(state=state, learner=learner.checkpoint()))
    for idx in range(state["round"], len(schedule)):
        stage, depths = schedule[idx]
        seed = fit["seed"] * 10000 + idx + 1
        torch.manual_seed(seed)
        blocks = [("train", "ideal", d) for d in depths]
        e = LongCampaign(c, base, blocks, seed, device, "train")
        s = Flight(c, e)
        for chunk in range(fit["chunks"]):
            stats = learner.ppo(s, 50 * fit["chunk_s"])
            if not all(math.isfinite(v) for v in stats.values()):
                raise FloatingPointError(stats)
            state["log"].append(
                dict(
                    round=idx + 1,
                    stage=stage,
                    seed=seed,
                    chunk=chunk + 1,
                    envs=e.n,
                    **stats,
                )
            )
            print(
                f'PPO round {idx+1}/{len(schedule)} chunk {chunk+1}/{fit["chunks"]} reward={stats["reward"]:.3f}',
                flush=True,
            )
        if idx + 1 == len(schedule) or schedule[idx + 1][0] != stage:
            q = validate(len(state["log"]))
            state["selection"].append(q)
            if rank(q) > rank(state["best"]):
                state.update(best=q, weights=copy.deepcopy(learner.m.state_dict()))
        state["round"] = idx + 1
        save(path, dict(state=state, learner=learner.checkpoint()))
        write(folder / "training.csv", state["log"])
        write(folder / "selection.csv", state["selection"])
    for tag, step, weights in [
        ("best", state["best"]["step"], state["weights"]),
        ("last", len(state["log"]), learner.m.state_dict()),
    ]:
        save(folder / (tag + ".pt"), dict(model=weights, step=step))
    print("Selected PPO update", state["best"]["step"])


def models(folder, c, device, baseline):
    result = {"F7-start": None}
    if baseline:
        return result, {}
    path = folder / "state.pt"
    if not path.exists():
        raise ValueError("train first, or use baseline")
    ck = torch.load(path, map_location=device, weights_only=True)
    state = ck["state"]
    if state["round"] != len(plan(c["long_range"]["fit"])):
        raise ValueError("unfinished training, resume with all")
    steps = {}
    for tag, step, weights in [
        ("best", state["best"]["step"], state["weights"]),
        ("last", len(state["log"]), ck["learner"]["models"]["actor"]),
    ]:
        net = Residual(c).to(device)
        net.load_state_dict(weights)
        result[tag] = net.eval()
        steps[tag] = step
    return result, steps
