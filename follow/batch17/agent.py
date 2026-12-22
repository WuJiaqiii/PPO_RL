"""Single-factor arms. Policy data are computed exclusively from causal sensors."""

import copy, math
from dataclasses import dataclass
import torch
from torch import nn
from ..batch16 import agent as old


@dataclass(frozen=True)
class Arm:
    feedback: str = "base"
    visual: str = "frame"
    algo: str = "ppo"
    critic: str = "s"
    reward: str = "base"
    change: str = "base"


ARMS = {
    "A0": Arm(),
    "A1": Arm(feedback="wide"),
    "A2": Arm(feedback="damping"),
    "A3": Arm(feedback="relative"),
    "A4": Arm(feedback="integral"),
    "A5": Arm(feedback="drag"),
    "A6": Arm(feedback="none"),
    "A7": Arm(feedback="slew"),
    "B1": Arm(visual="history"),
    "B2": Arm(visual="difference"),
    "B3": Arm(visual="filtered"),
    "B4": Arm(visual="scale"),
    "B5": Arm(visual="gru"),
    "C0": Arm(critic="o"),
    "C2": Arm(change="lr"),
    "C3": Arm(change="epochs"),
    "C4": Arm(change="courses"),
    "S0": Arm(algo="sac", critic="o"),
    "C5": Arm(algo="sac", critic="o", change="delay"),
    "C6": Arm(algo="sac", critic="o", change="guard"),
    "D1": Arm(reward="velocity"),
    "D2": Arm(reward="distance"),
    "D3": Arm(reward="center"),
    "D4": Arm(reward="delta"),
}
ALIASES = {"B0": "A0", "C1": "A0", "D0": "A0"}
GROUPS = {k: [t for t in ARMS if t.startswith(k)] for k in "ABCD"}
for k in "BCD":
    GROUPS[k].insert(0, "A0")
GROUPS["C"].insert(-2, "S0")


def select(arms=None, groups=None):
    names = arms or ([a for k in groups for a in GROUPS[k]] if groups else list(ARMS))
    return list(dict.fromkeys(ALIASES.get(a, a) for a in names))


# The same normalized apparent width used by Wide.observe, before its error cap.
def geometry(e):
    fx, fy, size = e.projection
    box = e.sensed
    scale = ((box[:, 2] / fx + box[:, 3] / fy) * 0.5).clamp_min(1.0e-6)
    z = size / scale
    raw = torch.stack(
        [e.gap - z, (0.5 - box[:, 0]) * z / fx, (0.5 - box[:, 1]) * z / fy], 1
    )
    return raw, scale.log()


class Signals:
    """One signal stream per rollout. No true target state in this class."""

    def __init__(self, arm, c):
        self.arm = arm
        self.p = c["control"]
        self.hist = None

    def push(self, o, raw, log_scale, dt, reset=None, action=None):
        p = self.p
        first = self.hist is None
        valid = torch.ones(len(o), device=o.device, dtype=torch.bool)
        if first:
            self.hist = old.History(o)
            self.raw = raw
            self.scale = log_scale
            self.smooth = torch.zeros_like(raw)
            self.integral = torch.zeros_like(raw[:, :2])
            reset = valid
        else:
            self.hist.advance(o, action)
            if reset is not None:
                self.hist.reset(reset, o)
        if reset is not None:
            valid = ~reset
        delta = ((raw - self.raw) / dt).clamp(-p["difference_cap"], p["difference_cap"])
        self.diff = torch.where(valid[:, None], delta, 0.0)
        self.smooth = torch.where(
            valid[:, None],
            self.smooth.lerp(self.diff, dt / (dt + p["filter_tau"])),
            0.0,
        )
        self.rate = torch.where(
            valid, ((log_scale - self.scale) / dt).clamp(-5, 5), 0.0
        )
        self.integral = torch.where(
            valid[:, None],
            (self.integral + dt * o[:, :2]).clamp(
                -p["integral_limit"], p["integral_limit"]
            ),
            0.0,
        )
        if self.arm.feedback in ("relative", "slew"):
            if first:
                self.target_est = torch.zeros_like(o[:, 3:5])
            target = o[:, 3:5] - self.diff[:, :2]
            self.target_est = torch.where(
                valid[:, None],
                self.target_est.lerp(target, dt / (dt + p["filter_tau"])),
                0.0,
            )
            if self.arm.feedback == "slew":
                # Start at measured ego velocity. Only the estimated reference is slew-limited.
                if first:
                    self.limited = o[:, 3:5]
                d = self.target_est - self.limited
                ratio = (
                    dt
                    * p["estimate_slew_mps2"]
                    / d.norm(dim=1, keepdim=True).clamp_min(1e-8)
                ).clamp_max(1.0)
                self.limited = torch.where(
                    valid[:, None], self.limited + ratio * d, o[:, 3:5]
                )
                self.relative = o[:, 3:5] - self.limited
            else:
                self.relative = o[:, 3:5] - self.target_est
        self.raw, self.scale = raw, log_scale
        self.current = o
        self.valid = valid
        return self.features()

    def features(self):
        o, p = self.current, self.p
        fb = self.arm.feedback
        self.effective = o[:, :3]
        if fb == "wide":
            # Scale the original budget, never amplify an already unsaturated error.
            norm = o[:, :2].norm(dim=1, keepdim=True)
            ratio = (
                p["budget_factor"]
                * norm
                / self.raw[:, :2].norm(dim=1, keepdim=True).clamp_min(1e-7)
            ).clamp_max(1)
            xy = self.raw[:, :2] * ratio
            o = torch.cat([xy, o[:, 2:]], 1)
            self.effective = o[:, :3]
        if fb in ("relative", "slew"):
            # Filter estimated target velocity rather than the inner damping term.
            return torch.cat([o, self.relative], 1)
        if fb == "integral":
            return torch.cat([o, self.integral], 1)
        k = self.arm.visual
        if k == "frame":
            return o
        if k == "history":
            return self.hist.actor(True)
        if k == "gru":
            # Re-evaluate all six frames during PPO updates, including GRU gradients.
            return torch.cat([o, self.hist.obs.flip(1).flatten(1)], 1)
        extra = {
            "difference": self.diff,
            "filtered": self.smooth,
            "scale": self.rate[:, None],
        }[k]
        return torch.cat([o, extra, self.valid[:, None]], 1)


class Temporal(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.gru = nn.GRU(13, w, batch_first=True)
        self.out = nn.Linear(w, 4)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        _, h = self.gru(x[:, 13:].reshape(-1, 6, 13))
        return self.out(h[0])


class Actor(old.Actor):
    def __init__(self, arm, c):
        super().__init__(
            old.Spec(arm.algo, False, arm.visual == "history", arm.critic), c["width"]
        )
        self.arm = arm
        self.p = c["control"]
        if arm.visual == "gru":
            self.actor = Temporal(c["width"])
        elif arm.visual in ("difference", "filtered", "scale"):
            self.actor = old.net(15 if arm.visual == "scale" else 17, c["width"], 4)
            nn.init.zeros_(self.actor[-1].weight)
            nn.init.zeros_(self.actor[-1].bias)
        if arm.feedback == "none":
            self.linear.requires_grad_(False)
            nn.init.zeros_(self.linear.weight)

    def parts(self, x):
        o = x[:, :13]
        p = self.p
        fb = self.arm.feedback
        if fb in ("damping", "relative", "slew"):
            vel = (
                x[:, 13:15]
                if fb in ("relative", "slew")
                else o[:, 3:5] * p["velocity_gain_ratio"]
            )
            o = torch.cat([o[:, :3], vel, o[:, 5:]], 1)
        linear = self.linear(o)
        if fb in ("integral", "drag"):
            if fb == "integral":
                term = p["integral_gain"] * x[:, 13:15]
            else:
                v = o[:, 3:5]
                drag = p["nominal_drag"] * v * v.norm(dim=1, keepdim=True)
                term = -5 * drag / (9.81**2 + drag.square().sum(1, keepdim=True)).sqrt()
            xterm, yterm = term.unbind(1)
            zero = torch.zeros_like(xterm)
            linear = linear + torch.stack([zero, -yterm, xterm, zero], 1)
        residual = self.actor(x if self.arm.visual != "frame" else x[:, :13])
        return linear, residual

    def forward(self, x):
        linear, residual = self.parts(x)
        return linear + residual


def shaping(arm, c, e, vel, a, prev, valid):
    w = c["reward"]
    k = arm.reward
    if k == "velocity":
        bonus = -w[k] * vel.square().sum(1)
    elif k == "distance":
        bonus = -w[k] * ((e.range - e.gap) / 3).abs()
    elif k == "center":
        bonus = -w[k] * ((e.box[:, :2] - 0.5) / 0.1).square().sum(1).clamp_max(9)
    elif k == "delta":
        # Replace the original action effort penalty. No synthetic action before reset.
        bonus = 0.02 * a.square().sum(1) - w[k] * (a - prev).square().sum(1) * valid
    else:
        return 0.0
    return torch.where(e.large, bonus, 0.0)


class Stream(old.Inputs):
    """The critic can read simulation-only features through value_input()."""

    def __init__(self, e, arm, c):
        self.arm, self.c = arm, c
        self.signals = Signals(arm, c)
        super().__init__(e, old.Spec(arm.algo, False, False, arm.critic))
        self.x = self.sense(self.hist.obs[:, 0])

    def sense(self, o, done=None, a=None):
        raw, log = geometry(self.e)
        raw = torch.where((self.e.position | ~self.e.visible[:, None]), o[:, :3], raw)
        log = torch.where(self.e.position.flatten(), 0.0, log)
        return self.signals.push(o, raw, log, self.e.dt, done, a)

    def actor(self):
        return self.x

    def transition(self, a):
        prev = self.hist.act[:, 0]
        valid = self.hist.age > 0
        r, b, t = super().transition(a)
        self.x = self.sense(self.hist.obs[:, 0], a=a)
        r = r + shaping(self.arm, self.c, self.e, self.rel_v, a, prev, valid)
        return r, b, t

    def reset(self, done):
        super().reset(done)
        # Reset only completed rows without advancing any continuing history.
        s = self.signals
        o = self.hist.obs[:, 0]
        raw, log = geometry(self.e)
        raw = torch.where((self.e.position | ~self.e.visible[:, None]), o[:, :3], raw)
        log = torch.where(self.e.position.flatten(), 0.0, log)
        s.hist.reset(done, o)
        s.raw = torch.where(done[:, None], raw, s.raw)
        s.scale = torch.where(done, log, s.scale)
        s.current = o
        s.valid = s.valid & ~done
        for k in ("diff", "smooth", "integral", "target_est"):
            if hasattr(s, k):
                setattr(s, k, torch.where(done[:, None], 0.0, getattr(s, k)))
        s.rate = torch.where(done, 0.0, s.rate)
        if self.arm.feedback in ("relative", "slew"):
            if self.arm.feedback == "slew":
                s.limited = torch.where(done[:, None], o[:, 3:5], s.limited)
                s.relative = o[:, 3:5] - s.limited
            else:
                s.relative = o[:, 3:5] - s.target_est
        self.x = s.features()


class Learner(old.Learner):
    """Reuse Batch16 PPO, SAC and replay semantics; delay policy updates only in C5."""

    def __init__(self, tag, c, device):
        self.arm = arm = ARMS[tag]
        self.c = c
        params = c["ablation"]
        q = copy.deepcopy(c[arm.algo])
        if arm.change == "epochs":
            q["epochs"] += params["extra_epochs"]
        if arm.change == "lr":
            q["actor_lr"] *= params["actor_lr_factor"]
        self.cfg = q
        self.m = Actor(arm, c).to(device)
        self.spec = self.m.spec
        self.opts = {"actor": torch.optim.Adam(self.m.parameters(), lr=q["actor_lr"])}
        self.models = {"actor": self.m}
        self.count = 0
        dim = old.DIMS[arm.critic]
        if arm.algo == "ppo":
            self.v = old.net(dim, c["width"], 1).to(device)
            self.models["value"] = self.v
            self.opts["value"] = torch.optim.Adam(
                self.v.parameters(), lr=q["critic_lr"]
            )
        else:
            self.q = nn.ModuleList(
                [old.net(dim + 4, c["width"], 1) for _ in range(2)]
            ).to(device)
            self.target = copy.deepcopy(self.q).requires_grad_(False)
            self.logalpha = nn.Parameter(
                torch.tensor(math.log(q["alpha"]), device=device)
            )
            self.buf = old.Replay(q["capacity"])
            self.models.update(q=self.q, target=self.target)
            self.opts.update(
                q=torch.optim.Adam(self.q.parameters(), lr=q["critic_lr"]),
                alpha=torch.optim.Adam([self.logalpha], lr=q["alpha_lr"]),
            )

    def checkpoint(self):
        return dict(super().checkpoint(), count=self.count)

    def restore(self, ck):
        super().restore(ck)
        self.count = ck["count"]

    def run(self, e, h):
        s = Stream(e, self.arm, self.c)
        if self.arm.algo == "ppo":
            out = self.ppo(s, h)
            return dict(out, actor_updates=out["gradient_steps"])
        rewards = []
        fails = []
        stats = []
        policy = []
        q = self.cfg
        delay = self.c["ablation"]["actor_delay"] if self.arm.change == "delay" else 1
        for i in range(h):
            with torch.no_grad():
                x, v = s.actor(), s.value_input()
                a = self.m.dist(x).sample().tanh()
                r, b, t = s.transition(a)
                self.buf.add(x, v, a, r, b, s.actor(), s.value_input())
                rewards.append(r)
                fails.append(b)
                s.reset(b | t)
            if self.buf.size >= q["warmup"] and (i + 1) % q["interval"] == 0:
                self.count += 1
                if self.count % delay == 0:
                    values = self.sac_step()
                    stats.append(values[[1, 4, 6]])
                    policy.append(values[[0, 2, 3, 5]])
                else:
                    stats.append(self.critic_only())
        out = old.metrics(rewards, fails, stats, "q_mse td_std critic_grad")
        keys = ["actor_loss", "alpha", "entropy", "actor_grad"]
        return dict(
            out,
            actor_updates=len(policy),
            **dict(
                zip(keys, torch.stack(policy).mean(0).tolist() if policy else [0.0] * 4)
            )
        )

    def critic_only(self):
        x, v, a, r, b, nx, nv = self.buf.sample(self.cfg["batch"])

        def qs(heads, obs, act):
            z = torch.cat([obs, act], 1)
            return torch.cat([head(z) for head in heads], 1)

        with torch.no_grad():
            na, lp = self.m.sample(nx)
            y = r + 0.995 * (~b) * (
                qs(self.target, nv, na).amin(1) - self.logalpha.exp() * lp
            )
        td = qs(self.q, v, a) - y[:, None]
        loss = td.square().mean()
        grad = old.clipped_step(self.opts["q"], loss, self.q.parameters())
        with torch.no_grad():
            for dst, src in zip(self.target.parameters(), self.q.parameters()):
                dst.lerp_(src, self.cfg["tau"])
        return torch.stack([loss, td.std(unbiased=False), grad]).detach()
