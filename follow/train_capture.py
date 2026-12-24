"""Residual PPO for the high-speed capture task."""

import copy
import math
from statistics import mean

import torch

from .capture import CaptureCampaign, make_capture_flight, evaluate_capture
from .io import save, write
from .ppo import Learner, Residual, clipped_step, gae, metrics
from .schedule import plan


def _merge(dst, src):
    for key, value in src.items():
        if isinstance(value, dict):
            _merge(dst.setdefault(key, {}), value)
        else:
            dst[key] = value
    return dst


class CaptureLearner(Learner):
    """PPO learner extended to terminal-success capture episodes."""

    def ppo(self, s, h):
        with torch.no_grad():
            data = []
            for _ in range(h):
                x, v = s.actor(), s.value_input()
                dist = self.m.dist(x)
                z = dist.sample()
                r, b, t, c = s.transition(z.tanh())
                data.append(
                    (
                        x,
                        v,
                        z,
                        dist.log_prob(z).sum(1),
                        r,
                        self.v(v).flatten(),
                        self.v(s.value_input()).flatten(),
                        b,
                        t,
                        c,
                    )
                )
                s.reset(b | t | c)
            x, v, z, old, r, pred, nxt, b, t, c = map(torch.stack, zip(*data))
            # Capture and safety failure are terminal: never bootstrap through
            # a success or a failure.  Time-limit timeout keeps the standard
            # repo treatment (done masks the GAE carry).
            failed = b | c
            adv = gae(r, pred, nxt, failed, b | t | c)
            ret = adv + pred
            td = r + 0.995 * (~failed) * nxt - pred
            ev = 1 - adv.var(unbiased=False) / ret.var(unbiased=False).clamp_min(1e-8)
            std = adv.std(unbiased=False)
            adv = (adv - adv.mean()) / (std + 1e-8)
            x, v, z, old, ret, adv = [t.flatten(0, 1) for t in (x, v, z, old, ret, adv)]
        stats = []
        for _ in range(self.cfg["epochs"]):
            for ix in torch.randperm(len(x), device=x.device).split(self.cfg["batch"]):
                dist = self.m.dist(x[ix])
                logratio = dist.log_prob(z[ix]).sum(1) - old[ix]
                ratio = logratio.exp()
                actor = (
                    -torch.minimum(
                        adv[ix] * ratio, adv[ix] * ratio.clamp(0.8, 1.2)
                    ).mean()
                    - 0.001 * dist.entropy().sum(1).mean()
                )
                value = (self.v(v[ix]).flatten() - ret[ix]).square().mean()
                ag = clipped_step(self.opts["actor"], actor, self.m.parameters())
                vg = clipped_step(self.opts["value"], value, self.v.parameters())
                stats.append(torch.stack([actor, value, ag, vg]).detach())
        with torch.no_grad():
            dl = self.m.dist(x).log_prob(z).sum(1) - old
            diag = dict(
                kl=float((dl.exp() - 1 - dl).mean()),
                clip_fraction=float(((dl.exp() - 1).abs() > 0.2).float().mean()),
                explained_variance=float(ev),
                adv_std=float(std),
                td_std=float(td.std(unbiased=False)),
            )
        out = dict(
            metrics(r, b, stats, "actor_loss value_mse actor_grad critic_grad"),
            **diag,
        )
        out.update(captures=int(c.sum()), capture_rate=float(c.float().mean()))
        return out


def rank_capture(q):
    return q["captured"], -q["capture_cost"], -q["min_distance"]


def train_capture(folder, c, device):
    folder.mkdir(exist_ok=True, parents=True)
    p = c["long_range"]
    fit = p["fit"]
    horizon = p["acquire_s"] + p["windows_s"][-1]
    torch.manual_seed(fit["seed"])
    learner = CaptureLearner(c, device)
    schedule = plan(fit)
    path = folder / "state.pt"

    def validate(step):
        rows = evaluate_capture(
            c, {"validation": learner.m}, fit["validation_seed"], device, True
        )
        costs = [r["capture_s"] if r["captured"] else horizon for r in rows]
        return dict(
            step=step,
            captured=mean(r["captured"] for r in rows),
            capture_cost=mean(costs),
            min_distance=mean(r["min_distance"] for r in rows),
            peak_speed=max(r["peak_speed"] for r in rows),
        )

    if path.exists():
        ck = torch.load(path, map_location=device, weights_only=True)
        learner.restore(ck["learner"])
        state = ck["state"]
        del ck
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
        stage_spec = fit["stages"][stage - 1]
        families = stage_spec.get("families")
        overrides = stage_spec.get("overrides")
        train_c = c
        if families or overrides:
            # Optional curriculum: a stage can restrict target families and
            # randomize the sensor/actuator/initial-speed distribution.
            # Validation/selection remains the full campaign.
            train_c = copy.deepcopy(c)
            if families:
                train_c["campaign"]["families"] = list(families)
                train_c["campaign"]["unseen"] = []
            if overrides:
                _merge(train_c, copy.deepcopy(overrides))
        seed = fit["seed"] * 10000 + idx + 1
        torch.manual_seed(seed)
        blocks = [("train", "ideal", d) for d in depths]
        e = CaptureCampaign(train_c, blocks, seed, device, "train")
        s = make_capture_flight(train_c, e)
        for chunk in range(fit["chunks"]):
            stats = learner.ppo(s, 50 * fit["chunk_s"])
            if not all(math.isfinite(v) for v in stats.values()):
                raise FloatingPointError(stats)
            state["log"].append(
                dict(
                    round=idx + 1,
                    stage=stage,
                    families=families or c["campaign"]["families"],
                    overrides=overrides or {},
                    seed=seed,
                    chunk=chunk + 1,
                    envs=e.n,
                    **stats,
                )
            )
            print(
                f'capture PPO round {idx+1}/{len(schedule)} chunk {chunk+1}/{fit["chunks"]} '
                f'reward={stats["reward"]:.3f} capture={stats["capture_rate"]:.3f}',
                flush=True,
            )
        if idx + 1 == len(schedule) or schedule[idx + 1][0] != stage:
            q = validate(len(state["log"]))
            state["selection"].append(q)
            if rank_capture(q) > rank_capture(state["best"]):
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
    print("Selected capture PPO update", state["best"]["step"])


def models_capture(folder, c, device, baseline):
    result = {"capture": None}
    if baseline:
        return result, {}
    path = folder / "state.pt"
    if not path.exists():
        raise ValueError("train first, or use baseline")
    ck = torch.load(path, map_location=device, weights_only=True)
    state = ck["state"]
    if state["round"] != len(plan(c["long_range"]["fit"])):
        raise ValueError("unfinished capture training, resume with all")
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
