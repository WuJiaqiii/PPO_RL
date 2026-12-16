"""Independent dimensionless fixed-point learning benchmark; no aircraft interface."""
import argparse
import json
import re
from pathlib import Path

import torch
from torch import nn

MODES = ('ppo', 'bc', 'bc_ppo', 'dagger', 'dagger_ppo')


class Toy:
    """Scalar abstract point with hidden damping; no CTBR, camera or moving target."""
    def __init__(self, n, device, difficulty=0, generator=None):
        self.x = torch.rand(n, device=device, generator=generator) * 1.2 - 0.6
        self.v = torch.rand(n, device=device, generator=generator) * 0.2 - 0.1
        self.drag = 0.1 + torch.rand(n, device=device, generator=generator) * (0.4 if difficulty else 0.1)
        self.failed = torch.zeros_like(self.x, dtype=torch.bool)

    def observe(self, normalized=True, asymmetric=False):
        o = torch.stack((self.x, self.v), -1)
        if not normalized:
            o = o * o.new_tensor([10., 20.])
        return torch.cat((o, self.drag[:, None]), -1) if asymmetric else o

    def teacher(self):
        return (-2 * self.x - 1.5 * self.v).clamp(-1, 1)

    def step(self, a, smooth=True):
        if a.shape != self.x.shape or not torch.isfinite(a).all():
            raise ValueError('invalid action')
        a = a.clamp(-1, 1)
        self.v = self.v + 0.1 * (a - self.drag * self.v)
        self.x = self.x + 0.1 * self.v
        self.failed |= self.x.abs() > 2
        r = -self.x.square() - 0.1 * self.v.square()
        if smooth:
            r -= 0.02 * a.square()
        return r - 2 * self.failed.float()


def network(n, out):
    return nn.Sequential(nn.Linear(n, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, out))


def log_prob(mean, raw):
    # Fixed exploration scale, Gaussian pre-squash density. Jacobian cancels in PPO ratio.
    return -0.5 * ((raw - mean) / 0.3).square()


def advantages(rewards, values, gamma=0.98, lam=0.95):
    # Fixed finite-horizon episodes, terminal bootstrap = 0.
    adv = torch.zeros_like(rewards)
    next_v = torch.zeros_like(values[0])
    carry = torch.zeros_like(next_v)
    for t in reversed(range(len(rewards))):
        carry = rewards[t] + gamma * next_v - values[t] + gamma * lam * carry
        adv[t] = carry
        next_v = values[t]
    return adv, adv + values


def evaluate(actor, cfg, seed, difficulty):
    device = next(actor.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        env = Toy(cfg['eval_envs'], device, difficulty, generator)
        errors, rewards, stable, effort = [], [], [], []
        for _ in range(cfg['steps']):
            a = actor(env.observe(cfg['normalize'])).squeeze(-1).tanh()
            rewards.append(env.step(a, cfg['effort_cost']))
            errors.append(env.x.square())
            stable.append((env.x.abs() <= 0.1) & (env.v.abs() <= 0.1))
            effort.append(a.square())
        success = (~env.failed) & torch.stack(stable[-min(10, cfg['steps']):]).all(0)
        return dict(success=float(success.float().mean()), failure=float(env.failed.float().mean()),
                    rmse=float(torch.stack(errors).mean().sqrt()), mean_effort=float(torch.stack(effort).mean()),
                    mean_return=float(torch.stack(rewards).sum(0).mean()))


def run(cfg, seed, device):
    torch.manual_seed(seed)
    actor = network(2, 1).to(device)
    critic = network(3 if cfg['asymmetric'] else 2, 1).to(device)
    ao, co = torch.optim.Adam(actor.parameters(), lr=0.001), torch.optim.Adam(critic.parameters(), lr=0.001)
    rows = []
    mode = cfg['mode']
    for stage in range(cfg['stages']):
        for round_no in range(cfg['rounds']):
            imitate = mode != 'ppo' and (mode != 'bc_ppo' or round_no < cfg['bc_rounds'])
            ppo = mode in ('ppo', 'dagger_ppo') or (mode == 'bc_ppo' and not imitate)
            bc_loss = None
            if imitate:
                env = Toy(cfg['envs'], device, stage)
                obs, labels, priv, rew = [], [], [], []
                with torch.no_grad():
                    for _ in range(cfg['steps']):
                        o = env.observe(cfg['normalize'])
                        p = env.observe(cfg['normalize'], cfg['asymmetric'])
                        label = env.teacher()
                        a = label if mode in ('bc', 'bc_ppo') else torch.where(torch.rand_like(label) < 0.5, label, actor(o).squeeze(-1).tanh())
                        obs.append(o); labels.append(label); priv.append(p)
                        rew.append(env.step(a, cfg['effort_cost']))
                o, y, p = map(torch.cat, (obs, labels, priv))
                for _ in range(cfg['updates']):
                    loss = (actor(o).squeeze(-1).tanh() - y).square().mean()
                    ao.zero_grad(); loss.backward(); ao.step()
                bc_loss = float(loss.detach())
                if cfg['critic_pretrain']:
                    rewards = torch.stack(rew)
                    _, ret = advantages(rewards, torch.zeros_like(rewards), lam=1.0)
                    for _ in range(cfg['updates']):
                        loss_v = (critic(p).squeeze(-1) - ret.flatten()).square().mean()
                        co.zero_grad(); loss_v.backward(); co.step()
            # Never apply PPO ratios to teacher/mixed trajectories. A separate on-policy batch is required.
            if ppo:
                env = Toy(cfg['envs'], device, stage)
                oo, pp, zz, ll, vv, rr = [], [], [], [], [], []
                with torch.no_grad():
                    for _ in range(cfg['steps']):
                        o1 = env.observe(cfg['normalize']); p1 = env.observe(cfg['normalize'], cfg['asymmetric'])
                        m = actor(o1).squeeze(-1); z1 = m + 0.3 * torch.randn_like(m)
                        oo.append(o1); pp.append(p1); zz.append(z1); ll.append(log_prob(m,z1)); vv.append(critic(p1).squeeze(-1))
                        rr.append(env.step(z1.tanh(), cfg['effort_cost']))
                o, p, z, old = map(torch.cat, (oo, pp, zz, ll))
                adv, ret = advantages(torch.stack(rr), torch.stack(vv))
                adv = adv.flatten(); ret = ret.flatten()
                adv = (adv-adv.mean()) / adv.std(unbiased=False).clamp_min(1e-6)
                for _ in range(cfg['updates']):
                    ratio = (log_prob(actor(o).squeeze(-1), z)-old).clamp(-20,20).exp()
                    loss = -torch.minimum(ratio*adv, ratio.clamp(0.8,1.2)*adv).mean()
                    ao.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(actor.parameters(), 0.5); ao.step()
                    loss_v = (critic(p).squeeze(-1)-ret).square().mean()
                    co.zero_grad(); loss_v.backward(); nn.utils.clip_grad_norm_(critic.parameters(), 0.5); co.step()
            if not all(torch.isfinite(q).all() for q in list(actor.parameters())+list(critic.parameters())):
                raise FloatingPointError('nonfinite network')
            score = evaluate(actor, cfg, seed+100000, stage)
            rows.append(dict(stage=stage, round=round_no+1, bc_loss=bc_loss, **score))
        if rows[-1]['success'] < cfg['gate'] or rows[-1]['failure'] > 0:
            break
    passed = rows[-1]['success'] >= cfg['gate'] and rows[-1]['failure'] == 0
    return dict(mode=mode, seed=seed, rows=rows, curriculum_pass=passed and rows[-1]['stage'] == cfg['stages']-1,
                holdout=[dict(stage=i, **evaluate(actor,cfg,seed+200000,i)) for i in range(rows[-1]['stage']+1)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', default='cpu'); p.add_argument('--smoke', action='store_true')
    a = p.parse_args(); torch.set_num_threads(1)
    data = json.loads(a.config.read_text())
    if not data['variants'] or not data['seeds'] or len(set(data['seeds'])) != len(data['seeds']):
        p.error('variants and unique seeds required')
    if any(not re.fullmatch(r'[a-zA-Z0-9_-]+', name) for name in data['variants']):
        p.error('invalid variant name')
    if any(type(seed) is not int or not 0 <= seed < 2**32 for seed in data['seeds']):
        p.error('invalid seed')
    a.out.mkdir(parents=True, exist_ok=False)
    total = len(data['variants'])*len(data['seeds']); done = 0
    for name, overrides in data['variants'].items():
        cfg = {**data['common'], **overrides}
        if a.smoke: cfg.update(envs=8, eval_envs=8, steps=8, rounds=2, bc_rounds=1, updates=1, stages=1)
        if cfg['mode'] not in MODES or min(cfg[k] for k in ('envs','eval_envs','steps','rounds','updates','stages')) < 1:
            raise ValueError('invalid experiment config')
        for seed in data['seeds']:
            result = run(cfg, seed, a.device)
            result.update(config=cfg, smoke=a.smoke, variant=name)
            (a.out/f'{name}_{seed}.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
            done += 1; print(f'[{done}/{total}] {name} seed={seed}', flush=True)


if __name__ == '__main__':
    main()
