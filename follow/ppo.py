import torch
from torch import nn
from torch.distributions import Normal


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


def save(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)
