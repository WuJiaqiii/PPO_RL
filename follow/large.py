"""Long baseline filming. NED world, level +X camera, metric stand-off."""

import torch
from .curriculum import Lessons
from .plant import Hold


def track(k, t, v, phase):
    s = t * v
    a = s / 45 + phase
    sn = a.sin() - phase.sin()
    cs = a.cos() - phase.cos()
    x = torch.where(
        k == 0, 0.0, torch.where(k == 3, 45 * sn, torch.where(k == 4, 38 * sn, s))
    )
    y = torch.where(
        k == 2,
        12 * sn,
        torch.where(
            k == 3,
            45 * cs,
            torch.where(
                k == 4,
                14 * ((2 * a).sin() - (2 * phase).sin()),
                torch.where(
                    k == 5, 16 * sn + 6 * ((s / 19 + phase).sin() - phase.sin()), 0.0
                ),
            ),
        ),
    )
    z = torch.where((k == 4) | (k == 5), 4 * cs, 0.0)
    return torch.stack((x, y, z), 1)


class Wide(Lessons):
    def __init__(self, courses, ids, device, key, h, world, windows=False):
        self.world = world
        self.windows = windows
        self.geo = torch.Generator(device=device).manual_seed(key + 51272)
        self.pixel_rng = torch.Generator(device=device).manual_seed(key + 61003)

        def field(values):
            return torch.as_tensor(values, device=device)[ids]

        opts = [a.get("large", {}) for a in courses]

        def param(k, default):
            return field([a.get(k, default) for a in opts])

        self.large = field([bool(a) for a in opts])
        self.gap = param("follow_m", 2.0)
        self.depth = param("depth", [2.0, 2.0])
        self.cruise = param("cruise", [1.0, 1.0])
        self.duration = param("duration_s", 0)
        self.size_noise = param("size_px", 0.0)
        self.center_noise = param("center_px", 0.0)
        self.error_limit = torch.where(self.large, float(world["max_error"]), 2.0)
        self.max_error_sq = self.error_limit.square()
        self.max_speed_sq = torch.where(
            self.large, float(world["speed_limit"]) ** 2, 4.0
        )
        self.near_limit = torch.where(self.large, float(world["min_range"]), 1.0)
        cam = world["camera"]
        w, hpx = cam["resolution"]
        self.res = torch.tensor([w, hpx], device=device)
        self.projection = tuple(
            torch.where(self.large, float(v), default)
            for v, default in zip(
                [cam["focal_px"] / w, cam["focal_px"] / hpx, cam["target_m"]],
                [0.5, 0.5, 0.3],
            )
        )
        self.limits = torch.tensor(world["bounds_m"], device=device)
        self.offset = torch.zeros(len(ids), device=device)
        self.noise_px = torch.zeros(len(ids), 4, device=device)
        self.profile = None
        super().__init__(courses, ids, device, key, h)

    def reset(self, mask):
        super().reset(mask)
        if not hasattr(self, "origin"):
            return
        use = mask & self.large
        q = torch.rand(self.n, 8, generator=self.geo, device=self.device)

        def choose(old, new):
            return torch.where(use[:, None], new, old)

        lo, hi = self.world["altitude_m"]
        base = torch.stack(
            [
                -0.40 * self.limits[0] + 0.10 * self.limits[0] * q[:, 0],
                (q[:, 1] - 0.5) * self.limits[1] * 0.7,
                -lo - (hi - lo) * q[:, 2],
            ],
            1,
        )
        d = self.depth[:, 0] + q[:, 3] * (self.depth[:, 1] - self.depth[:, 0])
        self.speed = torch.where(
            use,
            self.cruise[:, 0] + q[:, 4] * (self.cruise[:, 1] - self.cruise[:, 0]),
            self.speed,
        )
        if self.windows:
            # Sample near-track windows as well as initial approach, without changing test starts.
            late = use & (q[:, 5] > 0.4)
            self.offset = torch.where(
                use,
                torch.where(
                    late,
                    (self.duration - self.horizon * self.dt).clamp_min(0) * q[:, 6],
                    0.0,
                ),
                self.offset,
            )
            d = torch.where(late, (self.gap + 6 * (q[:, 7] - 0.5)).clamp_min(4.0), d)
        self.start = choose(getattr(self, "start", self.ref), base)
        self.ref = choose(
            self.ref, base + track(self.motion, self.offset, self.speed, self.phase)
        )
        shift = self.u.pos - self.origin
        shift[:, 0] = self.gap - d
        shift[:, 1:] *= d[:, None] * 0.25
        self.u.pos = choose(self.u.pos, self.ref + shift)
        self.noise_px.masked_fill_(mask[:, None], 0.0)
        self.measure()

    def route(self, t):
        return torch.where(
            self.large[:, None],
            self.start + track(self.motion, self.offset + t, self.speed, self.phase),
            super().route(t),
        )

    def measure(self):
        super().measure()
        self.visible &= ~self.large | (
            self.box[:, 2] * self.res[0] >= self.world["camera"]["min_px"]
        )

    def observe(self):
        self.measure()
        box = self.box.clone()
        box[:, 2:] *= 1 + self.bias + self.noise
        if self.profile is not None:
            box[:, 2:] *= self.profile
        box[:, :2] += self.noise_px[:, :2] * self.center_noise[:, None] / self.res
        box[:, 2:] += self.noise_px[:, 2:] * self.size_noise[:, None] / self.res
        box[:, 2:] = box[:, 2:].clamp_min(1e-5)
        self.sensed = box
        fx, fy, size = self.projection
        depth = size / ((box[:, 2] / fx + box[:, 3] / fy) * 0.5)
        err = torch.stack(
            [
                self.gap - depth,
                (0.5 - box[:, 0]) * depth / fx,
                (0.5 - box[:, 1]) * depth / fy,
            ],
            1,
        )
        # Saturate only the policy input. Scoring retains the full metric error.
        budget = (
            0.75
            + 1.25 * self.u.vel[:, :2].norm(dim=1, keepdim=True)
            + (0.48 * self.age[:, None] * self.dt).clamp_max(3.0)
        ).clamp_max(9)
        xy = err[:, :2] * (
            budget / err[:, :2].norm(dim=1, keepdim=True).clamp_min(1e-5)
        ).clamp_max(1.0)
        err = torch.where(
            self.large[:, None], torch.cat([xy, err[:, 2:].clamp(-2, 2)], 1), err
        )
        own = Hold.observe(self)
        return torch.where(
            self.position,
            own,
            torch.cat([torch.where(self.visible[:, None], err, 0.0), own[:, 3:]], 1),
        )

    def transition(self, a):
        self.noise_px = (
            torch.randn(
                self.n // self.copies, 4, device=self.device, generator=self.pixel_rng
            )
            .repeat(self.copies, 1)
            .clamp(-3, 3)
        )
        prev = self.err
        obs, reward, bad, end = super().transition(a)
        target = self.ref.clone()
        target[:, 0] += self.gap

        def outside(pos):
            return (
                (pos[:, :2].abs() > self.limits[:2] / 2).any(1)
                | (pos[:, 2] > 0)
                | (pos[:, 2] < -self.limits[2])
            )

        self.outside = outside(self.u.pos) | outside(target)
        bad |= self.large & self.outside
        progress = ((prev - self.err) / self.dt).clamp(-6, 6)
        cost = (self.err / 3).square().log1p()
        wide_reward = (
            1
            - 0.25 * cost
            + 0.2 * progress
            - 0.02 * a.square().sum(1)
            - 3 * obs[:, 6:9].square().sum(1)
            - 15 * bad
        )
        return obs, torch.where(self.large, wide_reward, reward), bad, end


@torch.no_grad()
def validate_wide(model, c, i, device):
    # Fixed cohort size keeps all noise and reset streams invariant after promotion.
    courses = c["courses"][8:]
    n = c["validation"]["n"]
    ids = torch.arange(len(courses), device=device).repeat_interleave(n)
    # Full missions are reserved for held-out evaluation. Score 12 seconds after settling.
    warm = [round(a["large"]["warmup_s"] * 50) for a in courses]
    ends = [
        min(round(a["large"]["duration_s"] * 50), w + 600)
        for a, w in zip(courses, warm)
    ]
    h = max(ends[: i - 7])
    env = Wide(courses, ids, device, 99100002, h, c["world"])
    start = torch.tensor(warm, device=device)[ids]
    stop = torch.tensor(ends, device=device)[ids]
    tol = torch.tensor([a["promotion"]["tolerance_m"] for a in courses], device=device)[
        ids
    ]
    dead = torch.zeros_like(ids, dtype=torch.bool)
    hits = torch.zeros_like(ids)
    sq = torch.zeros_like(env.err)
    obs = env.observe()
    for t in range(h):
        obs, _, bad, _ = env.transition(model(obs).tanh())
        dead |= (t < stop) & (bad | ~torch.isfinite(env.err))
        active = (t >= start) & (t < stop)
        hits += (
            active
            & ~dead
            & (env.err < tol)
            & ((env.box[:, :2] - 0.5).norm(dim=1) < 0.1)
        )
        sq += torch.where(active, torch.where(dead, 2 * tol, env.err).square(), 0.0)
    length = stop - start
    stats = (
        torch.stack([(~dead) & (hits * 10 >= 9 * length), sq / length], 1)
        .view(len(courses), n, 2)
        .mean(1)[: i - 7]
        .tolist()
    )
    return {
        a["name"]: dict(success=s, rmse=m**0.5) for a, (s, m) in zip(courses, stats)
    }
