"""PPO for a bounded correction to F7-start."""

import torch
from torch import nn


def net(n, w, out):
    return nn.Sequential(
        nn.Linear(n, w), nn.Tanh(), nn.Linear(w, w), nn.Tanh(), nn.Linear(w, out)
    )


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = net(25, c["width"], 4)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.logstd = nn.Parameter(torch.full((4,), -1.3))

    def forward(self, x):
        return self.net(x)

    def dist(self, x):
        return torch.distributions.Normal(
            self(x), self.logstd.clamp(-5, 0).exp(), validate_args=False
        )


def gae(reward, v, nv, failed, done):
    delta = reward + 0.995 * nv * (~failed) - v
    carry = 0.0
    out = []
    for d, end in zip(delta.flip(0), done.flip(0)):
        carry = d + 0.995 * 0.95 * (~end) * carry
        out.append(carry)
    return torch.stack(out[::-1])


def clipped_step(opt, loss, params):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    opt.step()
    return norm


class Learner:
    def __init__(self, c, device):
        self.cfg = c["ppo"]
        self.m = Residual(c).to(device)
        self.v = net(29, c["width"], 1).to(device)
        self.models = {"actor": self.m, "value": self.v}
        self.opts = {
            "actor": torch.optim.Adam(self.m.parameters(), lr=self.cfg["actor_lr"]),
            "value": torch.optim.Adam(self.v.parameters(), lr=self.cfg["critic_lr"]),
        }

    def checkpoint(self):
        ck = dict(
            models={k: m.state_dict() for k, m in self.models.items()},
            opts={k: o.state_dict() for k, o in self.opts.items()},
        )
        return ck

    def restore(self, ck):
        for k, m in self.models.items():
            m.load_state_dict(ck["models"][k])
        for k, o in self.opts.items():
            o.load_state_dict(ck["opts"][k])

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
