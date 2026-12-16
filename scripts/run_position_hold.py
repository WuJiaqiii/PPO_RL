"""Single-vehicle, fixed-point simulation benchmark. Run as a module."""

import argparse, json, time, csv
from pathlib import Path
import torch
from torch import nn
from torch.distributions import Normal
from scripts.run_basic_hover import FixedHover
from pursuit_rl.simulation.torch_backend import TorchPursuitBatch, exp_so3


class Hold(FixedHover):
    def __init__(self, n, device, seed, level, horizon):
        super().__init__(n, device, seed)
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.level, self.horizon = level, horizon
        self.ref = torch.tensor([0.0, 0.0, -10.0], device=device)
        self._rate_limits.fill_(1.0)
        self.cfg["physics"].update(thrust_delta=3.0, thrust_min=6.81, thrust_max=12.81)
        self.age = torch.zeros(n, dtype=torch.long, device=device)
        self.reset(torch.ones_like(self.failed))

    def reset(self, mask):
        s = [0.08, 0.25, 0.55][self.level]
        r = (2 * torch.rand(self.n, 11, generator=self.gen, device=self.device) - 1) * s
        u = self.u
        for k, val in dict(
            pos=self.ref + r[:, :3],
            vel=0.35 * r[:, 3:6],
            rot=exp_so3(0.2 * r[:, 6:9], self._eye),
            rate=torch.zeros_like(u.rate),
            thrust=torch.full_like(u.thrust, 9.81),
            tau_rate=0.12 + 0.05 * r[:, 9],
            tau_thrust=0.12 + 0.05 * r[:, 10],
            last_action=torch.zeros_like(u.last_action),
        ).items():
            setattr(
                u,
                k,
                torch.where(
                    mask.view((-1,) + (1,) * (val.ndim - 1)), val, getattr(u, k)
                ),
            )
        self.age.masked_fill_(mask, 0)

    def observe(self):
        u = self.u
        R = u.rot
        angles = torch.stack((R[:, 2, 1], -R[:, 2, 0], R[:, 1, 0]), 1)
        return torch.cat(
            (u.pos - self.ref, u.vel, angles, u.rate, (u.thrust[:, None] - 9.81) / 3), 1
        )

    def privileged(self):
        return torch.stack((self.u.tau_rate, self.u.tau_thrust), 1) * 10

    def transition(self, a):
        if a.shape != (self.n, 4):
            raise ValueError("Expected N x 4")
        diff = a - self.u.last_action
        TorchPursuitBatch._pursuer_step(self, a.clamp(-1, 1), self.dt)
        self.age += 1
        o = self.observe()
        p, v, r = [t.square().sum(1) for t in o[:, :9].chunk(3, 1)]
        bad = (
            (p > 4)
            | (v > 4)
            | (self.u.rot[:, 2, 2] < 0.866)
            | (self.u.rot[:, 0, 0] < 0.7)
        )
        cost = (
            3 * p
            + 0.6 * v
            + 3 * r
            + 0.02 * a.square().sum(1)
            + 0.01 * diff.square().sum(1)
        )
        return o, 1 - cost - 15 * bad, bad, self.age >= self.horizon


class Policy(nn.Module):
    def __init__(self, init):
        super().__init__()

        def mlp(n, k):
            return nn.Sequential(
                nn.Linear(n, 64),
                nn.Tanh(),
                nn.Linear(64, 64),
                nn.Tanh(),
                nn.Linear(64, k),
            )

        self.actor = mlp(13, 4)
        self.critic = mlp(15, 1)
        self.linear = nn.Linear(13, 4, bias=False)
        self.logstd = nn.Parameter(torch.full((4,), -2.3))
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.01)
            self.actor[-1].bias.zero_()
            w = self.linear.weight
            w.zero_()
            if init == "feedback":
                w[0, 2], w[0, 5] = 1.3, 1.1
                w[1, 1], w[1, 4], w[1, 6], w[1, 9] = -0.48, -1.1, -5.0, -0.35
                w[2, 0], w[2, 3], w[2, 7], w[2, 10] = 0.48, 1.1, -5.0, -0.35
                w[3, 8], w[3, 11] = -2.0, -0.2

    def forward(self, o):
        return self.linear(o) + self.actor(o)

    def dist(self, o):
        return Normal(self(o), self.logstd.clamp(-4, -0.5).exp(), validate_args=False)

    def value(self, o, priv):
        return self.critic(torch.cat((o, priv), 1)).flatten()


def gae(reward, v, nv, failed, done):
    delta = reward + 0.995 * nv * (~failed) - v
    carry = 0.0
    out = []
    for d, end in zip(delta.flip(0), done.flip(0)):
        carry = d + 0.995 * 0.95 * (~end) * carry
        out.append(carry)
    return torch.stack(out[::-1])


@torch.no_grad()
def collect(env, m, length):
    data = []
    for _ in range(length):
        o, priv = env.observe(), env.privileged()
        dist = m.dist(o)
        z = dist.sample()
        nxt, r, bad, timeout = env.transition(z.tanh())
        end = bad | timeout
        data.append(
            (
                o,
                priv,
                z,
                dist.log_prob(z).sum(1),
                r,
                m.value(o, priv),
                m.value(nxt, priv),
                bad,
                end,
            )
        )
        env.reset(end)
    o, p, z, lp, r, v, nv, bad, end = map(torch.stack, zip(*data))
    adv = gae(r, v, nv, bad, end)
    ret = adv + v
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    return (
        [a.flatten(0, 1) for a in (o, p, z, lp, adv, ret)],
        r.mean().item(),
        bad.sum().item(),
    )


def update(m, opt, batch, c):
    stats = []
    n = len(batch[0])
    for _ in range(c["epochs"]):
        for idx in torch.randperm(n, device=batch[0].device).split(c["batch"]):
            o, p, z, old, adv, ret = [t[idx] for t in batch]
            dist = m.dist(o)
            # Fixed tanh Jacobian cancels in the likelihood ratio for stored latents.
            logratio = dist.log_prob(z).sum(1) - old
            ratio = logratio.exp()
            policy = -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
            value = (m.value(o, p) - ret).square().mean()
            loss = policy + 0.5 * value - 0.001 * dist.entropy().sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 0.5, error_if_nonfinite=True)
            opt.step()
            stats.append(
                torch.stack([policy, value, (ratio - 1 - logratio).mean()]).detach()
            )
    return dict(
        zip(["policy_loss", "value_mse", "kl"], torch.stack(stats).mean(0).tolist())
    )


@torch.no_grad()
def evaluate(m, c, device, level, seed, trace=None):
    e = Hold(c["eval_n"], device, seed, level, c["horizon"])
    dead = torch.zeros_like(e.failed)
    samples = []
    path = []
    for t in range(e.horizon):
        o = e.observe()
        a = m(o).tanh() if m is not None else torch.zeros(e.n, 4, device=device)
        nxt, _, bad, _ = e.transition(a)
        obs = torch.where(dead[:, None], obs, nxt) if t else nxt
        dead = dead | bad
        samples.append(torch.stack([x.norm(dim=1) for x in obs[:, :9].chunk(3, 1)], 1))
        if trace:
            path.append(torch.cat((obs[0], a[0], dead[:1].float())))
    x = torch.stack(samples)
    if not x.isfinite().all():
        raise FloatingPointError("nonfinite trajectory")
    stable = (x[-50:, :, :2] < 0.1).all((0, 2)) & (x[-50:, :, 2] < 0.087).all(0) & ~dead
    if trace:
        with trace.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                "time dn de dd vn ve vd R32 negR31 R21 wx wy wz thrust_offset_norm a0 a1 a2 a3 failed".split()
            )
            for i, row in enumerate(torch.stack(path).tolist()):
                w.writerow([(i + 1) * e.dt, *row])
    return dict(
        stable=stable.float().mean().item(),
        failed=dead.float().mean().item(),
        rmse=x[:, :, 0].square().mean().sqrt().item(),
        final_speed=x[-1, :, 1].mean().item(),
        final_error=x[-1, :, 0].mean().item(),
    )


def save(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/basic_hover/position.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--seed", type=int, default=71)
    ap.add_argument("--init", choices=["feedback", "scratch"], default="feedback")
    ap.add_argument("--updates", type=int, help="absolute total update budget")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--eval", type=Path)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    out, d = args.out, args.device
    torch.set_num_threads(1)
    if d == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA unavailable")
    ck = None
    if args.resume or args.eval:
        ck = torch.load(
            args.eval or out / "latest.pt", map_location="cpu", weights_only=True
        )
        c = ck["config"]
        if args.resume and ck["device"] != d:
            ap.error("Resume on original device")
    else:
        c = json.loads(Path(args.config).read_text())
        c.update(seed=args.seed, init=args.init, smoke=args.smoke)
        if args.smoke:
            c.update(
                n=8,
                horizon=12,
                length=8,
                eval_n=8,
                epochs=2,
                batch=32,
                updates=2,
                interval=1,
            )
    if args.updates is not None:
        c["updates"] = args.updates
    if (
        min(
            c[k]
            for k in [
                "updates",
                "length",
                "epochs",
                "batch",
                "eval_n",
                "n",
                "interval",
                "horizon",
                "patience",
            ]
        )
        < 1
    ):
        ap.error("Invalid budget")
    if not c["smoke"] and c["horizon"] < 50:
        ap.error("Need at least one second")
    torch.manual_seed(c["seed"])
    m = Policy(c["init"]).to(d)
    initial = Policy(c["init"]).to(d)
    initial.load_state_dict(m.state_dict())
    if ck:
        m.load_state_dict(ck["model"])
        initial.load_state_dict(ck["initial"])
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    if not args.eval:
        opt = torch.optim.Adam(
            [
                {
                    "params": list(m.actor.parameters())
                    + list(m.linear.parameters())
                    + [m.logstd],
                    "lr": c["lr"],
                },
                {"params": m.critic.parameters(), "lr": 0.001},
            ]
        )
        level = start = streak = 0
        best = None
        if ck:
            opt.load_state_dict(ck["opt"])
            level, start, streak, best = map(
                ck.get, ["level", "step", "streak", "best"]
            )
            if c["updates"] <= start:
                ap.error("Increase --updates beyond saved step")
        env = Hold(c["n"], d, c["seed"] + level, level, c["horizon"])
        if ck:
            for k, v in ck["u"].items():
                setattr(env.u, k, v.to(d))
            env.age = ck["age"].to(d)
            env.gen.set_state(ck["gen"])
            torch.set_rng_state(ck["rng"])
            if d == "cuda":
                torch.cuda.set_rng_state(ck["gpu"])
        # A crash between checkpoints can leave uncommitted log rows.
        log = out / "train.jsonl"
        if ck and log.exists():
            lines = log.read_text().splitlines()[:start]
            tmp = out / "train.tmp"
            tmp.write_text(
                "".join(
                    row + "\n"
                    for row in lines
                    if row.strip() and json.loads(row)["step"] <= start
                )
            )
            tmp.replace(log)
        (out / "config.json").write_text(json.dumps(c, indent=2))
        t = time.monotonic()
        for i in range(start + 1, c["updates"] + 1):
            data, reward, fails = collect(env, m, c["length"])
            row = dict(
                step=i,
                level=level,
                reward=reward,
                failures=fails,
                **update(m, opt, data, c),
            )
            if i % c["interval"] == 0 or i == c["updates"]:
                val = evaluate(m, c, d, level, 100001 + level)
                row["validation"] = val
                score = (val["stable"], -val["failed"], -val["rmse"])
                improved = best is None or score > best
                if improved:
                    best = score
                oldlevel = level
                if i % c["interval"] == 0:
                    streak = (
                        streak + 1
                        if val["stable"] >= c["threshold"] and val["failed"] == 0
                        else 0
                    )
                    if streak >= c["patience"] and level < 2:
                        level += 1
                        streak, best = 0, None
                        env = Hold(c["n"], d, c["seed"] + level, level, c["horizon"])
                state = dict(
                    step=i,
                    level=level,
                    streak=streak,
                    best=best,
                    device=d,
                    config=c,
                    initial=initial.state_dict(),
                    model=m.state_dict(),
                    opt=opt.state_dict(),
                    u=vars(env.u),
                    age=env.age,
                    gen=env.gen.get_state(),
                    rng=torch.get_rng_state(),
                    gpu=torch.cuda.get_rng_state() if d == "cuda" else None,
                )
                save(out / "latest.pt", state)
                if improved:
                    save(out / f"best_L{oldlevel}.pt", state)
            eta = (time.monotonic() - t) * (c["updates"] - i) / (i - start)
            print(
                f"{i}/{c['updates']} {100*i/c['updates']:.1f}% L{row['level']} reward={reward:.4f} ETA={eta:.0f}s",
                row.get("validation", ""),
                flush=True,
            )
            with (out / "train.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
    result = {
        "smoke": c["smoke"],
        "init": c["init"],
        "step": ck["step"] if args.eval else c["updates"],
        "levels": {},
    }
    for level in range(3):
        result["levels"][level] = {
            name: evaluate(
                net,
                c,
                d,
                level,
                200001 + level,
                out / f"trace_L{level}.csv" if name == "trained" else None,
            )
            for name, net in [("trained", m), ("initial", initial), ("zero", None)]
        }
    (out / "holdout.json").write_text(json.dumps(result, indent=2))
    print(out / "holdout.json", flush=True)


if __name__ == "__main__":
    run()
