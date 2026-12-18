"""Time-continuous filming schedules. Integrate a smoothstep envelope on route speed."""

import torch
from .scene import Filming

MIX = [
    ("still", 10),
    ("line", 20),
    ("sine", 20),
    ("circle", 20),
    ("eight", 10),
    ("still", 10),
]
TASKS = {
    "T01": [("still", 30)],
    **{
        f"T0{i}": [("still", 5), (k, 50), ("still", 5)]
        for i, k in enumerate(["line", "sine", "circle", "eight"], 2)
    },
    "T06": MIX,
    "T07": [
        ("still", 10),
        ("line", 30),
        ("sine", 40),
        ("circle", 40),
        ("eight", 50),
        ("still", 10),
    ],
    "T08": MIX,
}
HZ = 50


def spans(task, smoke=False):
    start = 0
    for phase, seconds in TASKS[task]:
        stop = start + (12 if smoke else seconds * HZ)
        yield start, stop, phase
        start = stop


def clock(t, d):
    ramp = min(1.0, d / 2)

    def edge(x):
        u = x / ramp
        return ramp * (u**3 - 0.5 * u**4)

    return torch.where(
        t < ramp,
        edge(t),
        torch.where(t > d - ramp, d - ramp - edge(d - t), t - 0.5 * ramp),
    )


def route(task, phase, smoke=False):
    chunks = []
    phase = phase[None, :]
    origin = phase.new_zeros((1, phase.numel(), 3))
    for start, stop, k in spans(task, smoke):
        t = clock(
            torch.arange(1, stop - start + 1, device=phase.device)[:, None] / HZ,
            (stop - start) / HZ,
        )
        angle = phase + 0.55 * t
        s = angle.sin() - phase.sin()
        c = angle.cos() - phase.cos()
        zero = torch.zeros_like(s)
        x, y, z = {
            "still": (zero, zero, zero),
            "line": (0.22 * t + zero, zero, zero),
            "sine": (0.14 * t + zero, 0.38 * s, zero),
            "circle": (0.52 * s, 0.52 * c, zero),
            "eight": (
                0.48 * s,
                0.27 * ((2 * angle).sin() - (2 * phase).sin()),
                0.10 * c,
            ),
        }[k]
        chunks.append(origin + torch.stack((x, y, z), 2))
        origin = chunks[-1][-1:]
    return torch.cat(chunks)


class Mission(Filming):
    def __init__(self, tasks, n, d, seed, smoke):
        super().__init__(n * len(tasks), d, seed, 10000, (0,))
        # Share first batch of initial states and phases across all tasks.
        initial = Filming(n, d, seed, 10000, (0,))
        self.phase = initial.phase.repeat(len(tasks))
        for name, v in vars(initial.u).items():
            setattr(self.u, name, v[:n].repeat((len(tasks),) + (1,) * (v.ndim - 1)))
        self.paths = [route(task, self.phase[:n], smoke) for task in tasks]
        self.horizon = max(map(len, self.paths))
        self.path = (
            torch.cat(
                [
                    torch.cat([p, p[-1:].expand(self.horizon - len(p), -1, -1)])
                    for p in self.paths
                ],
                1,
            )
            + self.origin
        )
        self.index = 0

    def route(self, t):
        x = self.path[self.index]
        self.index += 1
        return x
