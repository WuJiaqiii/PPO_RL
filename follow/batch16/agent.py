"""Batch16 P0 policy, causal input isolation and learner implementations."""

from typing import NamedTuple
import math, copy
import torch
from torch import nn
from torch.distributions import Normal
from ..ppo import Policy, gae


class Spec(NamedTuple):
    algo: str
    sf: bool
    history: bool
    critic: str


ARMS = {
    "M00": Spec("ppo", False, False, "o"),
    "M01": Spec("sac", False, False, "o"),
    "M10": Spec("ppo", True, False, "o"),
    "M11": Spec("sac", True, False, "o"),
    "H0": Spec("ppo", True, True, "o"),  # K0
    "H1": Spec("sac", True, True, "h"),
    "H2": Spec("sac", True, True, "relative"),
    "K1": Spec("ppo", True, True, "s"),
    "K2": Spec("ppo", True, True, "h"),
    "K3": Spec("ppo", True, True, "hs"),
}
# o=13, three observations + two validity flags = 41, h includes five prior actions.
DIMS = {"o": 13, "h": 61, "relative": 70, "s": 29, "hs": 90}


class History:
    def __init__(self, o):
        self.obs = o[:, None].expand(-1, 6, -1)
        self.act = o.new_zeros(len(o), 5, 4)
        self.age = torch.zeros(len(o), device=o.device, dtype=torch.long)

    def advance(self, o, a):
        self.obs = torch.cat((o[:, None], self.obs[:, :5]), 1)
        self.act = torch.cat((a[:, None], self.act[:, :4]), 1)
        self.age += 1

    def reset(self, mask, o):
        self.obs = torch.where(mask[:, None, None], o[:, None], self.obs)
        self.act.masked_fill_(mask[:, None, None], 0)
        self.age.masked_fill_(mask, 0)

    def actor(self, use_history):
        if not use_history:
            return self.obs[:, 0]
        return torch.cat(
            [
                self.obs[:, 0],
                self.obs[:, 2],
                self.obs[:, 5],
                (self.age >= 2)[:, None],
                (self.age >= 5)[:, None],
            ],
            1,
        )


class Inputs:
    """Only training calls value_input. Derivatives are backward differences."""

    def __init__(self, e, spec):
        self.e, self.spec = e, spec
        self.hist = History(e.observe())
        self.rel_v = torch.zeros_like(e.ref)
        self.rel_a = torch.zeros_like(e.ref)

    def actor(self):
        return self.hist.actor(self.spec.history)

    def value_input(self):
        e = self.e
        k = self.spec.critic
        if k == "o":
            return self.hist.actor(False)
        h = torch.cat([self.hist.actor(True), self.hist.act.flatten(1)], 1)
        if k == "h":
            return h
        rel = torch.cat([e.ref - e.u.pos, self.rel_v, self.rel_a], 1)
        if k == "relative":
            return torch.cat([h, rel], 1)
        # Simulator proxy; not a claim of a complete Markov state.
        s = torch.cat(
            [
                rel,
                self.hist.actor(False)[:, 3:],
                e.privileged(),
                e.wind[:, None],
                e.u.drag[:, None],
                e.bias,
                e.noise,
                e.noise_px,
            ],
            1,
        )
        return s if k == "s" else torch.cat([h, s], 1)

    def transition(self, a):
        e = self.e
        prev = e.ref - e.u.pos
        o, r, bad, timeout = e.transition(a)
        vel = (e.ref - e.u.pos - prev) / e.dt
        self.rel_a = torch.where(
            (self.hist.age > 0)[:, None], (vel - self.rel_v) / e.dt, 0.0
        )
        self.rel_v = vel
        self.hist.advance(o, a)
        return r, bad, timeout

    def reset(self, done):
        self.e.reset(done)
        self.hist.reset(done, self.e.observe())
        for t in (self.rel_a, self.rel_v):
            t.masked_fill_(done[:, None], 0)


def net(n, w, out, sf=False):
    layers = [nn.Linear(n, w)]
    layers.extend([nn.LayerNorm(w), nn.ELU()] if sf else [nn.Tanh()])
    layers.extend([nn.Linear(w, w), nn.ELU() if sf else nn.Tanh(), nn.Linear(w, out)])
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, spec, w):
        super().__init__()
        self.spec = spec
        self.linear = Policy("feedback").linear
        self.actor = net(41 if spec.history else 13, w, 4, spec.sf)
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.logstd = nn.Parameter(torch.full((4,), -2.3))

    def forward(self, x):
        return self.linear(x[:, :13]) + self.actor(x)

    def dist(self, x):
        return Normal(self(x), self.logstd.clamp(-5, 0.5).exp(), validate_args=False)

    def sample(self, x):
        d = self.dist(x)
        z = d.rsample()
        logdet = 2 * (math.log(2) - z - nn.functional.softplus(-2 * z))
        return z.tanh(), (d.log_prob(z) - logdet).sum(1)


def clipped_step(opt, loss, params):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    opt.step()
    return norm


class Replay:
    """Ring stores pre-reset successors and true failures, never time-limit terminals."""

    def __init__(self, capacity):
        self.cap = capacity
        self.size = self.pos = 0
        self.data = []

    def add(self, *cols):
        n = len(cols[0])
        if n > self.cap:
            raise ValueError("capacity < envs")
        if not self.data:
            self.data = [x.new_zeros((self.cap, *x.shape[1:])) for x in cols]
        a = min(n, self.cap - self.pos)
        for buf, x in zip(self.data, cols):
            buf[self.pos : self.pos + a].copy_(x[:a])
            if n > a:
                buf[: n - a].copy_(x[a:])
        self.size = min(self.cap, self.size + n)
        self.pos = (self.pos + n) % self.cap

    def sample(self, n):
        ix = torch.randint(self.size, (n,), device=self.data[0].device)
        return [x[ix] for x in self.data]


class Learner:
    def __init__(self, tag, c, device):
        self.spec = spec = ARMS[tag]
        self.cfg = q = c[spec.algo]
        self.m = Actor(spec, c["width"]).to(device)
        self.models = {"actor": self.m}
        self.opts = {"actor": torch.optim.Adam(self.m.parameters(), lr=q["actor_lr"])}
        dim = DIMS[spec.critic]
        if spec.algo == "ppo":
            self.v = net(dim, c["width"], 1).to(device)
            self.models["value"] = self.v
            self.opts["value"] = torch.optim.Adam(
                self.v.parameters(), lr=q["critic_lr"]
            )
        else:
            self.q = nn.ModuleList([net(dim + 4, c["width"], 1) for _ in range(2)]).to(
                device
            )
            self.target = copy.deepcopy(self.q).requires_grad_(False)
            self.logalpha = nn.Parameter(
                torch.tensor(math.log(q["alpha"]), device=device)
            )
            self.buf = Replay(q["capacity"])
            self.models.update(q=self.q, target=self.target)
            self.opts.update(
                q=torch.optim.Adam(self.q.parameters(), lr=q["critic_lr"]),
                alpha=torch.optim.Adam([self.logalpha], lr=q["alpha_lr"]),
            )

    def checkpoint(self):
        ck = dict(
            models={k: m.state_dict() for k, m in self.models.items()},
            opts={k: o.state_dict() for k, o in self.opts.items()},
        )
        if self.spec.algo == "sac":
            ck.update(alpha=self.logalpha.detach(), replay=vars(self.buf))
        return ck

    def restore(self, ck):
        for k, m in self.models.items():
            m.load_state_dict(ck["models"][k])
        for k, o in self.opts.items():
            o.load_state_dict(ck["opts"][k])
        if self.spec.algo == "sac":
            self.logalpha.data.copy_(ck["alpha"])
            vars(self.buf).update(ck["replay"])

    def run(self, e, h):
        s = Inputs(e, self.spec)
        if self.spec.algo == "ppo":
            return self.ppo(s, h)
        stats = []
        rewards = []
        fail = []
        q = self.cfg
        for i in range(h):
            with torch.no_grad():
                x, v = s.actor(), s.value_input()
                a = self.m.dist(x).sample().tanh()
                r, b, t = s.transition(a)
                self.buf.add(x, v, a, r, b, s.actor(), s.value_input())
                rewards.append(r)
                fail.append(b)
                s.reset(b | t)
            if self.buf.size >= q["warmup"] and (i + 1) % q["interval"] == 0:
                stats.append(self.sac_step())
        if not stats:
            raise ValueError("No SAC gradients: check warmup and interval")
        return metrics(
            rewards,
            fail,
            stats,
            "actor_loss q_mse alpha entropy td_std actor_grad critic_grad",
        )

    def sac_step(self):
        c = self.cfg
        x, v, a, r, b, nx, nv = self.buf.sample(c["batch"])
        alpha = self.logalpha.detach().exp()

        def qs(mods, state, act):
            obs = torch.cat([state, act], 1)
            return torch.cat([model(obs) for model in mods], 1)

        with torch.no_grad():
            na, nlp = self.m.sample(nx)
            y = r + 0.995 * (~b) * (qs(self.target, nv, na).amin(1) - alpha * nlp)
        td = qs(self.q, v, a) - y[:, None]
        loss = td.square().mean()
        vg = clipped_step(self.opts["q"], loss, self.q.parameters())
        self.q.requires_grad_(False)
        action, lp = self.m.sample(x)
        actor = (alpha * lp - qs(self.q, v, action).amin(1)).mean()
        ag = clipped_step(self.opts["actor"], actor, self.m.parameters())
        self.q.requires_grad_(True)
        clipped_step(
            self.opts["alpha"],
            -self.logalpha * (lp.detach() - 4).mean(),
            [self.logalpha],
        )
        with torch.no_grad():
            for dst, src in zip(self.target.parameters(), self.q.parameters()):
                dst.lerp_(src, c["tau"])
        return torch.stack(
            [actor, loss, alpha, -lp.mean(), td.std(unbiased=False), ag, vg]
        ).detach()

    def ppo(self, s, h):
        with torch.no_grad():
            data = []
            for _ in range(h):
                x, v = s.actor(), s.value_input()
                dist = self.m.dist(x)
                z = dist.sample()
                r, b, t = s.transition(z.tanh())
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
                        b | t,
                    )
                )
                s.reset(b | t)
            x, v, z, old, r, pred, nxt, b, end = map(torch.stack, zip(*data))
            adv = gae(r, pred, nxt, b, end)
            ret = adv + pred
            td = r + 0.995 * (~b) * nxt - pred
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
        return dict(
            metrics(r, b, stats, "actor_loss value_mse actor_grad critic_grad"), **diag
        )


def metrics(r, b, stats, names):
    if isinstance(r, list):
        r, b = torch.stack(r), torch.stack(b)
    return dict(
        reward=float(r.mean()),
        failures=int(b.sum()),
        gradient_steps=len(stats),
        **dict(zip(names.split(), torch.stack(stats).mean(0).tolist()))
    )
