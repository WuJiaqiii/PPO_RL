"""Batched on-policy course sampling and fixed validation cohorts."""

import torch
from .config import ROUTES
from .scene import Filming, filming_observation
from .plant import Hold


def split(n, i, ratio):
    # Reserve a row for the current course. Rotate sampled history via random assignment.
    past = min(n - 1, round(n * ratio)) if i else 0
    return past


class Lessons(Filming):
    def __init__(self, courses, ids, device, key, h):
        n = len(ids)
        self.ids = ids

        def field(values):
            return torch.tensor(values, device=device)[ids]

        self.initial_scale = field([a["initial"] for a in courses])[:, None]
        self.wind_mask = field([a["wind"] for a in courses])
        self.position = field([a["sensor"] == "position" for a in courses])[:, None]
        self.sensor_rng = torch.Generator(device=device).manual_seed(key + 31000)
        self.motion_rng = torch.Generator(device=device).manual_seed(key + 32000)
        self.bias = torch.zeros(n, 1, device=device)
        self.noise = torch.zeros_like(self.bias)
        self.speed = torch.ones(n, device=device)
        self.bounds = field([a["speed"] for a in courses])
        self.count = field([len(a["routes"]) for a in courses])
        routes = [[ROUTES.index(r) for r in a["routes"]] for a in courses]
        size = max(map(len, routes))
        self.table = field([r + [0] * (size - len(r)) for r in routes])
        b = [a["bbox"] for a in courses]
        self.frame = field([x["mode"] == "frame" for x in b])[:, None]
        self.width = field([x["bias"] if x["mode"] != "clean" else 0 for x in b])[
            :, None
        ]
        self.sigma = field([x["jitter"] if x["mode"] != "clean" else 0 for x in b])[
            :, None
        ]
        super().__init__(n, device, key, h, (0,), any(a["wind"] for a in courses))

    def draw(self):
        return (
            2 * torch.rand(self.n, 1, device=self.device, generator=self.sensor_rng) - 1
        ) * self.width

    def reset(self, mask):
        super().reset(mask)
        if not hasattr(self, "origin"):
            return
        q = torch.rand(self.n, 2, device=self.device, generator=self.motion_rng)
        idx = (q[:, 0] * self.count).long()
        self.motion = torch.where(
            mask, self.table.gather(1, idx[:, None]).flatten(), self.motion
        )
        self.speed = torch.where(
            mask,
            self.bounds[:, 0] + q[:, 1] * (self.bounds[:, 1] - self.bounds[:, 0]),
            self.speed,
        )
        self.bias = torch.where(mask[:, None], self.draw(), self.bias)
        self.noise.masked_fill_(mask[:, None], 0.0)

    def route(self, t):
        return super().route(t * self.speed)

    def observe(self):
        self.measure()
        own = Hold.observe(self)
        box = self.box.clone()
        box[:, 2:] *= 1 + self.bias + self.noise
        return torch.where(
            self.position, own, filming_observation(box, own[:, 3:], self.visible)
        )

    def transition(self, a):
        self.bias = torch.where(self.frame, self.draw(), self.bias)
        self.noise = self.sigma * torch.randn(
            self.n, 1, device=self.device, generator=self.sensor_rng
        ).clamp(-3, 3)
        return super().transition(a)


def sample(c, i, ratio, device, key):
    n = c["envs"]
    past = split(n, i, ratio)
    ids = torch.full((n,), i, device=device)
    if past:
        ids[:past] = torch.randint(
            i,
            (past,),
            device=device,
            generator=torch.Generator(device=device).manual_seed(key + 33000),
        )
    if "world" in c and i >= 8:
        from .large import Wide

        return Wide(
            c["courses"][: i + 1],
            ids,
            device,
            key,
            c["horizon"],
            c["world"],
            windows=True,
        )
    return Lessons(c["courses"][: i + 1], ids, device, key, c["horizon"])


@torch.no_grad()
def validate_courses(model, c, i, device):
    if "world" in c:
        base = dict(c, courses=c["courses"][:8])
        del base["world"]
        stats = validate_courses(model, base, min(i, 7), device)
        if i >= 8:
            from .large import validate_wide

            stats.update(validate_wide(model, c, i, device))
        return stats
    v = c["validation"]
    n = v["n"]
    courses = c["courses"][: i + 1]
    # Each course gets an invariant stream even when the number of cohorts grows.
    env = Lessons(
        c["courses"],
        torch.arange(len(c["courses"]), device=device).repeat_interleave(n),
        device,
        99100001,
        v["steps"],
    )
    tol = torch.tensor(
        [a["promotion"]["tolerance_m"] for a in c["courses"]], device=device
    ).repeat_interleave(n)
    dead = torch.zeros_like(tol, dtype=torch.bool)
    hits = torch.zeros_like(tol)
    sq = torch.zeros_like(tol)
    obs = env.observe()
    for t in range(v["steps"]):
        obs, _, bad, _ = env.transition(model(obs).tanh())
        dead |= bad | ~torch.isfinite(env.err)
        if t >= v["warmup"]:
            hits += (
                (~dead) & (env.err < tol) & ((env.box[:, :2] - 0.5).norm(dim=1) < 0.1)
            )
            sq += torch.where(dead, 2.0, env.err).square()
    steps = v["steps"] - v["warmup"]
    passed = ((~dead) & (hits * 10 >= 9 * steps)).float()
    stats = (
        torch.stack([passed, sq / steps], 1)
        .reshape(-1, n, 2)
        .mean(1)[: len(courses)]
        .tolist()
    )
    return {
        a["name"]: dict(success=s, rmse=m**0.5) for a, (s, m) in zip(courses, stats)
    }


def advance(c, i, state, stats):
    a = c["courses"][i]
    p = a["promotion"]
    score = stats[a["name"]]
    ok = score["success"] >= p["success_rate"] and score["rmse"] <= p["rmse_m"]
    drop = max(
        [0.0]
        + [
            baseline - stats[name]["success"]
            for name, baseline in state["baseline"].items()
        ]
    )
    forgotten = drop > c["validation"]["max_drop"] + 1e-7
    if c["mode"] == "replay" and forgotten:
        state["ratio"] = min(c["validation"]["max_replay"], state["ratio"] + 0.1)
        ok = False
    state["streak"] = state["streak"] + 1 if ok else 0
    passed = (
        state["streak"] >= p["consecutive"]
        and state["step"] >= a["training"]["min_updates"]
    )
    return passed, drop
