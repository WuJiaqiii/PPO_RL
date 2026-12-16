"""Training on a mixture of fixed-point hold disturbances only."""

import torch
from scripts.run_position_hold import Hold, exp_so3, collect, update, Policy, save
from scripts.hold_audit import audit
from scripts.batch03_metrics import write_csv


class Mixed:
    def __init__(self, n, device, seed, horizon):
        self.env = Hold(n, device, seed, 2, horizon)
        self.gen = torch.Generator(device=device).manual_seed(seed + 10000)
        self.case = torch.zeros(n, 1, device=device)
        self.drift = torch.zeros_like(self.env.u.vel)
        self.read = self.env.observe()
        self.last = self.read.clone()
        self.lag = self.read.clone()
        self.reset(torch.ones_like(self.env.failed))

    def rand(self, k):
        return (
            2 * torch.rand(self.env.n, k, device=self.env.device, generator=self.gen)
            - 1
        )

    def draw_case(self, q):
        return torch.where(q < -0.6, 0, torch.where(q < 0.2, 3, 8))

    def reset(self, mask):
        e = self.env
        e.reset(mask)
        u = e.u
        select = mask[:, None]
        q = self.rand(1)
        # 20% A0, 40% A3, 40% A8
        self.case = torch.where(
            select, self.draw_case(q), self.case
        )
        combo = select & (self.case == 8)
        u.pos = torch.where(combo, e.ref + self.rand(3) * 0.95, u.pos)
        u.vel = torch.where(combo, self.rand(3) * 0.45, u.vel)
        u.rot = torch.where(
            combo[:, :, None], exp_so3(self.rand(3) * 0.22, e._eye), u.rot
        )
        for field, center, spread in [
            ("drag", 0.1, 0.04),
            ("tau_rate", 0.12, 0.06),
            ("tau_thrust", 0.12, 0.06),
        ]:
            base = getattr(u, field)
            if field == "drag":
                base = torch.where(mask, 0.1, base)
            setattr(
                u,
                field,
                torch.where(
                    combo[:, 0], center + spread * self.rand(1).flatten(), base
                ),
            )
        vector = self.rand(3)
        vector[:, 2] = 0
        self.drift = torch.where(
            select, torch.nn.functional.normalize(vector, dim=1), self.drift
        )
        o = e.observe()
        self.last = torch.where(select, o, self.last)
        self.lag = torch.where(select, o, self.lag)
        self.read = torch.where(select, self.sensor(o), self.read)

    def sensor(self, o):
        z = self.lag.clone()
        z[:, :6] += 0.015 * self.rand(6)
        return torch.where(self.case == 8, z, o)

    def observe(self):
        return self.read

    def privileged(self):
        return self.env.privileged()

    def transition(self, a):
        e = self.env
        gust = (self.case == 8) & (e.age[:, None] >= 100) & (e.age[:, None] < 125)
        e.u.vel = e.u.vel + e.dt * self.drift * (0.2 * (self.case > 0) + 0.75 * gust)
        nxt, r, bad, timeout = e.transition(a)
        self.lag, self.last = self.last, nxt
        self.read = self.sensor(nxt)
        return self.read, r, bad, timeout


def train(folder, initial, seed, device, c, progress):
    folder.mkdir(exist_ok=True)
    latest = folder / "latest.pt"
    torch.manual_seed(seed)
    model = Policy("scratch").to(device)
    opt = torch.optim.Adam(
        [
            {
                "params": list(model.actor.parameters())
                + list(model.linear.parameters())
                + [model.logstd],
                "lr": 3e-5,
            },
            {"params": model.critic.parameters(), "lr": 0.001},
        ]
    )
    history = []
    best = None
    if latest.exists():
        ck = torch.load(latest, map_location="cpu", weights_only=True)
        opt.load_state_dict(ck["opt"])
        history, best = ck["history"], ck["best"]
        model.load_state_dict(ck["model"])
    elif initial is not None:
        model.load_state_dict(initial.state_dict())
    progress(len(history), folder.name)
    for i in range(len(history) + 1, c["updates"] + 1):
        # Independent complete episode batches make restart boundaries deterministic.
        key = 1000000 + seed * 10000 + i
        torch.manual_seed(key)
        env = Mixed(c["n"], device, key, c["steps"])
        batch, reward, fail = collect(env, model, c["steps"])
        row = dict(step=i, reward=reward, failures=fail, **update(model, opt, batch, c))
        for case in (0, 3, 8):
            for metric in ("stable", "failed", "rmse_m"):
                row[f"A{case}_{metric}"] = ""
        if i % c["interval"] == 0 or i == c["updates"]:
            vals = []
            for case in (0, 3, 8):
                v = audit({"val": model}, case, 91000, c["val_n"], c["steps"], device)[
                    0
                ][0]
                vals.append(v)
                for metric in ("stable", "failed", "rmse_m"):
                    row[f"A{case}_{metric}"] = v[metric]
            score = (
                -sum(v["failed"] for v in vals),
                min(v["stable"] for v in vals),
                -sum(v["rmse_m"] for v in vals),
            )
            if best is None or score > best:
                best = score
                save(
                    folder / "best.pt",
                    dict(model=model.state_dict(), step=i, score=score),
                )
        history.append(row)
        save(
            latest,
            dict(
                step=i,
                model=model.state_dict(),
                opt=opt.state_dict(),
                best=best,
                history=history,
            ),
        )
        write_csv(folder / "train.csv", history)
        progress(1, folder.name)
    ck = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"])
    return model.eval(), ck["step"]
