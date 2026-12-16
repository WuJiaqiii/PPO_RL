"""Isolated fixed-altitude learning with the repository's single-vehicle plant.
No target, camera, navigation, or policy export. Only collective thrust is learned.
"""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from pursuit_rl.simulation.torch_backend import TorchPursuitBatch


class FixedHover:
    dt = 0.02
    physics_hz = 1000
    substeps = 20

    def __init__(self, n, device, seed, stage=0):
        self.n, self.device = n, torch.device(device)
        g = torch.Generator(device=self.device).manual_seed(seed)
        def rand():
            return torch.rand(n, device=self.device, generator=g)
        self._eye = torch.eye(3, device=self.device).expand(n, 3, 3).clone()
        self._rate_limits = torch.tensor([0.1, 0.1, 0.1], device=self.device)
        self.cfg = {'physics': dict(hover_thrust=9.81, gravity=9.81,
                    thrust_delta=1.0, thrust_min=8.81, thrust_max=10.81, substeps=self.substeps)}
        z = torch.zeros(n, 3, device=self.device)
        self.u = SimpleNamespace(pos=z.clone(), vel=z.clone(), rate=z.clone(), rot=self._eye.clone(),
            thrust=torch.full((n,), 9.81, device=self.device), drag=torch.full((n,), 0.1, device=self.device),
            tau_rate=torch.full((n,), 0.12, device=self.device), tau_thrust=torch.full((n,), 0.12, device=self.device),
            mass_ratio=torch.ones(n, device=self.device), last_action=torch.zeros(n,4,device=self.device))
        self.u.pos[:, 2] = -10 + (rand()-0.5)*(0.2 if stage == 0 else 0.5)
        if stage:
            self.u.vel[:, 2] = (rand()-0.5)*0.2
        self.failed = torch.zeros(n, device=self.device, dtype=torch.bool)
        self.first_failure = torch.full((n,), -1, device=self.device, dtype=torch.long)
        self.tick = 0

    def observe(self):
        return torch.stack((self.u.pos[:,2]+10, self.u.vel[:,2], self.u.thrust-9.81), dim=1)

    @torch.no_grad()
    def step(self, a):
        if a.shape != (self.n,) or not torch.isfinite(a).all():
            raise ValueError('invalid scalar thrust action')
        action = torch.zeros(self.n,4,device=self.device)
        action[:,0] = a.clamp(-1,1)
        # Never call the target environment constructor or its step/reset methods.
        # Check every physical substep; failed slots are frozen.
        for _ in range(self.substeps):
            live = ~self.failed
            old = {k:getattr(self.u,k).clone() for k in ('pos','vel','rate','rot','thrust','last_action')}
            self.cfg['physics']['substeps'] = 1
            try:
                TorchPursuitBatch._pursuer_step(self, action, 1/self.physics_hz)
            finally:
                self.cfg['physics']['substeps'] = self.substeps
            for k,v in old.items():
                value = getattr(self.u,k)
                mask = live.reshape((self.n,) + (1,)*(value.ndim-1))
                setattr(self.u,k,torch.where(mask,value,v))
            self.tick += 1
            finite = torch.isfinite(self.u.pos).all(1) & torch.isfinite(self.u.vel).all(1) & torch.isfinite(self.u.rot).all((1,2)) & torch.isfinite(self.u.thrust) & torch.isfinite(self.u.rate).all(1)
            if not bool(finite.all()):
                raise FloatingPointError('nonfinite plant state')
            bad = live & (((self.u.pos[:,2]+10).abs() > 1) | (self.u.vel.norm(dim=1)>1) |
                          (self.u.rot[:,2,2] < math.cos(math.radians(10))))
            self.first_failure[bad] = self.tick
            self.failed |= bad
        o = self.observe()
        return torch.where(self.failed, torch.full_like(a,-2.0),
                           -(o[:,0].square()+0.2*o[:,1].square()+0.01*a.clamp(-1,1).square()))


def net(n):
    return nn.Sequential(nn.Linear(3,32),nn.Tanh(),nn.Linear(32,n))


def evaluate(actor, cfg, seed, stage, device):
    e = FixedHover(cfg['eval_envs'],device,seed,stage)
    errors, stable = [], []
    with torch.no_grad():
        for _ in range(cfg['steps']):
            e.step(actor(e.observe()).squeeze(-1).tanh() if actor is not None else torch.zeros(e.n,device=e.device))
            o=e.observe(); errors.append(o[:,0].square())
            stable.append((o[:,0].abs()<=0.1)&(o[:,1].abs()<=0.1))
    success = torch.stack(stable[-min(cfg['steps'],25):]).all(0)&~e.failed
    return {'success_rate':float(success.float().mean()),'failure_rate':float(e.failed.float().mean()),
            'altitude_rmse_m':float(torch.stack(errors).mean().sqrt()),'physics_ticks':e.tick}


def run(cfg, seed, device):
    torch.manual_seed(seed)
    actor, critic = net(1).to(device), net(1).to(device)
    ao,co=torch.optim.Adam(actor.parameters(),lr=0.001),torch.optim.Adam(critic.parameters(),lr=0.001)
    rows=[]
    for stage in range(2):
        for rd in range(cfg['rounds']):
            env=FixedHover(cfg['envs'],device,seed+stage*10000+rd,stage)
            obs, raw, rewards, values = [],[],[],[]
            with torch.no_grad():
                for _ in range(cfg['steps']):
                    o=env.observe(); m=actor(o).squeeze(-1); z=m+0.2*torch.randn_like(m)
                    obs.append(o); raw.append(z); values.append(critic(o).squeeze(-1)); rewards.append(env.step(z.tanh()))
            o,z=torch.cat(obs),torch.cat(raw)
            val,rew=torch.stack(values),torch.stack(rewards)
            # Fixed finite-horizon objective, failed slots remain absorbing.
            adv=torch.zeros_like(rew); carry=torch.zeros_like(rew[0]); nxt=torch.zeros_like(carry)
            for t in reversed(range(len(rew))):
                carry=rew[t]+0.99*nxt-val[t]+0.99*0.95*carry; adv[t]=carry; nxt=val[t]
            ret=(adv+val).flatten(); adv=adv.flatten(); adv=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-6)
            with torch.no_grad(): old=-0.5*((z-actor(o).squeeze(-1))/0.2).square()
            for _ in range(cfg['updates']):
                lp=-0.5*((z-actor(o).squeeze(-1))/0.2).square(); ratio=(lp-old).clamp(-20,20).exp()
                loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()
                value_loss=(critic(o).squeeze(-1)-ret).square().mean()
                if not bool(torch.isfinite(loss)&torch.isfinite(value_loss)): raise FloatingPointError('nonfinite loss')
                ao.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(actor.parameters(),.5,error_if_nonfinite=True); ao.step()
                co.zero_grad(); value_loss.backward(); nn.utils.clip_grad_norm_(critic.parameters(),.5,error_if_nonfinite=True); co.step()
            score=evaluate(actor,cfg,seed+500000,stage,device)
            rows.append(dict(stage=stage,round=rd+1,**score))
            print(f'stage={stage} round={rd+1}/{cfg["rounds"]} success={score["success_rate"]:.3f}',flush=True)
        if score['success_rate']<cfg['gate'] or score['failure_rate']>0: break
    return {'seed':seed,'rows':rows,'holdout':[dict(stage=i,**evaluate(actor,cfg,seed+600000,i,device)) for i in range(stage+1)],
            'zero_thrust_adjustment_baseline':[dict(stage=i,**evaluate(None,cfg,seed+600000,i,device)) for i in range(stage+1)],
            'curriculum_pass':stage==1 and score['success_rate']>=cfg['gate'] and score['failure_rate']==0}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True,type=Path); p.add_argument('--out',required=True,type=Path)
    p.add_argument('--device',default='cpu'); p.add_argument('--seed',type=int,default=71); p.add_argument('--smoke',action='store_true')
    a=p.parse_args(); torch.set_num_threads(1); cfg=json.loads(a.config.read_text())
    if a.smoke: cfg.update(envs=2,eval_envs=2,steps=4,rounds=1,updates=1)
    if any(type(cfg[k]) is not int or cfg[k]<1 for k in ('envs','eval_envs','steps','rounds','updates')) or not 0<cfg['gate']<=1: p.error('invalid config')
    a.out.mkdir(parents=True,exist_ok=False)
    result=run(cfg,a.seed,a.device); result.update(config=cfg,smoke=a.smoke,plant='torch_backend single-vehicle physics; not archived Course19 plant',physics_hz=1000,control_hz=50)
    (a.out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()
