"""Batch 15 paired camera perturbations and causal scale features."""

import math
import torch
from .large import Wide
from .ppo import Policy


# Fixed capacity and identical initialization across ablations.
class ScalePolicy(Policy):
    def __init__(self, feature):
        super().__init__("feedback")
        self.feature = feature
        self.extra = torch.nn.Linear(4, 4, bias=False)
        torch.nn.init.zeros_(self.extra.weight)

    def forward(self, x):
        return super().forward(x[:, :13]) + self.extra(x[:, 13:17])

    def value(self, x, p):
        return super().value(x[:, :13], p)


class Stream:
    """One history advance per simulation tick, even with vector auto-reset."""

    def __init__(self, e, mode, consistency=False):
        self.env = e
        self.mode = mode
        self.consistency = consistency
        self.frames = None
        self.obs = self.encode(e.observe())

    def features(self, log, reset=None):
        if self.frames is None:
            self.frames = log[:, None].expand(-1, 25)
        if reset is None:
            rates = [
                ((log - self.frames[:, -k]) / (k * 0.02)).clamp(-5, 5)
                for k in (1, 5, 25)
            ]
            self.frames = torch.cat([self.frames[:, 1:], log[:, None]], 1)
        else:
            self.frames = torch.where(reset[:, None], log[:, None], self.frames)
            rates = [torch.zeros_like(log)] * 3
        extra = torch.stack([log, *rates], 1)
        if self.mode == "raw":
            extra.zero_()
        elif self.mode == "log":
            extra[:, 1:] = 0
        elif self.mode == "rate":
            extra[:, [0, 1, 3]] = 0
        elif self.mode != "multi":
            raise ValueError(self.mode)
        return extra

    def encode(self, o, reset=None):
        e = self.env
        # Mean angular size relative to the commanded framing, no true depth.
        fx, fy, size = e.projection
        w, h = e.sensed[:, 2:].unbind(1)
        log = ((w / fx + h / fy) * 0.5 * e.gap / size).clamp_min(1e-6).log()
        log = torch.where(e.visible & ~e.position.flatten(), log, 0.0)
        extra = self.features(log, reset)
        pieces = [o, extra]
        if self.consistency:
            # Recompute from the same sensor draw, including the original saturation.
            bias = e.bias
            for factor in (0.9, 1.1):
                e.bias = bias + (factor - 1) * (1 + bias + e.noise)
                alt = e.observe()
                aug = extra.clone()
                if self.mode in ("multi", "log"):
                    aug[:, 0] += math.log(factor) * (~e.position.flatten() & e.visible)
                pieces.extend([alt, aug])
            e.bias = bias
        return torch.cat(pieces, 1)

    def observe(self):
        return self.obs

    def privileged(self):
        return self.env.privileged()

    def transition(self, a):
        o, r, b, t = self.env.transition(a)
        self.obs = self.encode(o)
        return self.obs, r, b, t

    def reset(self, mask):
        self.env.reset(mask)
        fresh = self.encode(self.env.observe(), mask)
        self.obs = torch.where(mask[:, None], fresh, self.obs)


def cases(c, group):
    q = c.get(group, {})
    if group == "A":
        for route in q["routes"]:
            for pct in q["percent"]:
                yield dict(route=route, profile=f"bias{pct:+g}", bias=pct / 100)
            for period in q["periods"]:
                yield dict(route=route, profile=f"drift{period}", period=period)
            for profile in q["extra"]:
                yield dict(route=route, profile=profile)
    elif group == "B":
        for route in q["routes"]:
            for depth in q["depths"]:
                for speed in q["speeds"]:
                    for profile in q["profiles"]:
                        yield dict(
                            route=route, profile=profile, depth=depth, speed=speed
                        )
    elif group == "D":
        for profile in q["profiles"]:
            for route in q["routes"]:
                yield dict(route=route, profile=profile)
            for radius in q["radii"]:
                for speed in q["speeds"]:
                    for direction in (-1, 1):
                        yield dict(
                            route="circle",
                            profile=profile,
                            radius=radius,
                            speed=speed,
                            direction=direction,
                        )
    elif group == "long":
        for profile in c["D"]["long_profiles"]:
            yield dict(route="tour", profile=profile)
    else:
        raise ValueError(group)


def course(c, base, routes, depth, speed, h):
    return dict(
        base["courses"][-1],
        routes=routes,
        wind=True,
        bbox=dict(mode="clean", bias=0.0, jitter=0.0),
        large=dict(
            depth=depth,
            cruise=speed,
            follow_m=c["gap"],
            duration_s=h / 50,
            warmup_s=0,
            size_px=0.0,
            center_px=0.0,
        ),
    )


class Trials(Wide):
    def __init__(self, c, base, rows, n, seed, device, h):
        courses = [
            course(c, base, [r["route"]], c["depth"], c["speed"], h) for r in rows
        ]
        ids = torch.arange(len(rows), device=device).repeat_interleave(n)
        super().__init__(courses, ids, device, seed, h, base["world"])
        # Tile a single random draw before applying each experimental factor.
        src = Wide(courses, ids[:n], device, seed, h, base["world"])
        self.copies = len(rows)

        def tile(x):
            return x.repeat((len(rows),) + (1,) * (x.ndim - 1))

        def field(fn):
            return torch.tensor([float(fn(r)) for r in rows], device=device)[ids]

        for name, v in vars(src.u).items():
            setattr(self.u, name, tile(v))
        for name in ("start", "ref", "phase", "speed"):
            setattr(self, name, tile(getattr(src, name)))
        d = self.gap + self.ref[:, 0] - self.u.pos[:, 0]
        self.initial_depth = field(lambda r: r.get("depth", 0))
        self.initial_depth = torch.where(self.initial_depth > 0, self.initial_depth, d)
        self.u.pos[:, 0] = self.ref[:, 0] + self.gap - self.initial_depth
        self.u.pos[:, 1:] = (
            self.ref[:, 1:]
            + (self.u.pos[:, 1:] - self.ref[:, 1:]) * (self.initial_depth / d)[:, None]
        )
        v = field(lambda r: r.get("speed", 0))
        self.speed = torch.where(v > 0, v, self.speed)
        self.radius = field(lambda r: r.get("radius", 45))
        self.direction = field(lambda r: r.get("direction", 1))

        def mask(*names):
            return field(lambda r: r["profile"] in names)

        self.fixed = field(lambda r: r.get("bias", 0)) + 0.1 * (
            mask("plus", "pos_noise") - mask("minus", "neg_noise")
        )
        self.period = field(
            lambda r: r.get("period", 30 if r["profile"] in ("drift", "mixed") else 0)
        )
        self.walk = mask("walk")
        self.offset_bias = torch.zeros_like(self.walk)
        self.aspect = 0.1 * (mask("wide_box") - mask("tall_box"))
        self.gust = mask("gust", "mixed")
        self.size_noise = mask("jitter", "neg_noise", "pos_noise", "mixed")
        self.center_noise = 2 * self.size_noise
        self.scale = 1 + self.fixed
        self.rng.manual_seed(seed + 6001)
        self.walk_rng = torch.Generator(device=device).manual_seed(seed + 82001)
        self.measure()

    def route(self, t):
        ref = super().route(t)
        a = self.phase + self.direction * t * self.speed / self.radius
        shift = torch.stack(
            [
                self.radius * (a.sin() - self.phase.sin()),
                self.radius * (a.cos() - self.phase.cos()),
                torch.zeros_like(a),
            ],
            1,
        )
        return torch.where((self.motion == 3)[:, None], self.start + shift, ref)

    def observe(self):
        if hasattr(self, "aspect"):
            self.profile = torch.stack(
                [self.scale + self.aspect, self.scale - self.aspect], 1
            )
        return super().observe()

    def transition(self, a):
        t = (self.age + 1) * self.dt
        self.u.vel[:, 1] += self.dt * self.gust * 0.6 * torch.sin(t * 1.7)
        step = torch.randn(
            self.n // self.copies, device=self.device, generator=self.walk_rng
        ).repeat(self.copies)
        self.offset_bias = (self.offset_bias + 0.003 * step * self.walk).clamp(
            -0.2, 0.2
        )
        self.scale = (
            1
            + self.fixed
            + self.offset_bias
            + 0.1
            * (self.period > 0)
            * torch.sin(2 * math.pi * t / self.period.clamp_min(1))
        )
        return super().transition(a)
