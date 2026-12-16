"""Single fixed point. The only ablation here is the training distribution."""

import time
import torch
from scripts.batch03_hold import Mixed
from scripts.batch03_metrics import write_csv
from scripts.run_position_hold import Policy, collect, update, save
from scripts.b04_precision import evaluate


class Distribution(Mixed):
    def __init__(self, n, d, key, steps, arm, fraction):
        self.arm = arm
        self.fraction = fraction
        self.random_force = torch.zeros(n, 1, device=d)
        self.noise = torch.Generator(device=d).manual_seed(key + 20000)
        super().__init__(n, d, key, steps)

    def draw_case(self, q):
        if self.arm == "B00":
            return super().draw_case(q)
        if self.arm == "B01":
            return torch.full_like(q, 3)
        if self.arm == "B02":
            return torch.full_like(q, 5)
        if self.arm == "B04":
            if self.fraction < 1 / 3:
                return torch.zeros_like(q)
            if self.fraction < 2 / 3:
                return torch.where(q < 0, 3, 5)
        if self.arm not in ("B03", "B04", "B05"):
            raise ValueError(self.arm)
        return torch.where(
            q < -0.5, 0, torch.where(q < 0, 3, torch.where(q < 0.5, 5, 8))
        )

    def reset(self, mask):
        super().reset(mask)
        self.random_force.masked_fill_(mask[:, None], 0.0)

    def transition(self, a):
        if self.arm in ("B00", "B01"):
            return super().transition(a)
        e = self.env
        gust = (self.case == 8) & (e.age[:, None] >= 100) & (e.age[:, None] < 125)
        noise = 2 * torch.rand(e.n, 1, device=e.device, generator=self.noise) - 1
        self.random_force = (
            0.94 * self.random_force + (0.05 if self.arm == "B05" else 0.1) * noise
        )
        mag = torch.where(
            self.case == 5,
            self.random_force.clamp(-0.4, 0.4),
            0.2 * (self.case > 0) + 0.75 * gust,
        )
        e.u.vel = e.u.vel + e.dt * self.drift * mag
        nxt, r, b, t = e.transition(a)
        self.lag, self.last = self.last, nxt
        self.read = self.sensor(nxt)
        return self.read, r, b, t


def train(folder, base, arm, seed, c, d, progress):
    model = Policy("scratch")
    model.load_state_dict(
        torch.load(base, map_location="cpu", weights_only=True)["model"]
    )
    model.to(d)
    opt = torch.optim.Adam(
        [
            dict(
                params=[
                    p
                    for k, p in model.named_parameters()
                    if not k.startswith("critic.")
                ],
                lr=3e-5,
            ),
            dict(params=model.critic.parameters(), lr=0.001),
        ]
    )
    path = folder / "latest.pt"
    history = []
    if path.exists():
        ck = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        history = ck["log"]
    for i in range(len(history), c["updates"]):
        start = time.monotonic()
        key = 3000000 + seed * 10000 + i
        torch.manual_seed(key)
        env = Distribution(c["n"], d, key, c["steps"], arm, (i + 0.5) / c["updates"])
        batch, reward, fail = collect(env, model, c["steps"])
        log = dict(
            step=i + 1,
            decisions=(i + 1) * c["n"] * c["steps"],
            reward=reward,
            failures=fail,
            **update(model, opt, batch, c),
        )
        log["seconds"] = time.monotonic() - start
        history.append(log)
        save(
            path,
            dict(model=model.state_dict(), optimizer=opt.state_dict(), log=history),
        )
        write_csv(folder / "train.csv", history)
        progress(f'{folder.name} update {i+1}/{c["updates"]}')
    # Fixed final policy, no selection against the test set.
    result = []
    for case in [0, 1, 2, 3, 9]:
        for test in c["tests"]:
            r = evaluate({arm: model}, case, test, c["eval_n"], c["eval_steps"], d)[0]
            result.append(dict(train_seed=seed, **r))
    return result
