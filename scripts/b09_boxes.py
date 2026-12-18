"""Causal box postprocessing. No simulator, range or policy inputs."""

import csv
import math
import torch

METHODS = ("raw", "temporal", "calibrated", "combined")


def fit_gain(measured, reference):
    """Estimate per-axis multiplicative detector gain from independent annotations."""
    if (
        measured.ndim != 2
        or measured.shape != reference.shape
        or measured.shape[1] != 2
        or len(measured) < 10
    ):
        raise ValueError("Need >=10 paired width/height samples")
    for x in (measured, reference):
        if not torch.isfinite(x).all() or (x <= 0).any():
            raise ValueError("Sizes must be finite and positive")
    return (measured.log() - reference.log()).quantile(0.5, dim=0).exp()


def load_gain(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        pairs = torch.tensor(
            [
                [float(r[k]) for k in ("w", "h", "ref_w", "ref_h")]
                for r in csv.DictReader(f)
            ],
            dtype=torch.float64,
        )
    if pairs.ndim != 2:
        raise ValueError("Empty calibration file")
    return fit_gain(pairs[:, :2], pairs[:, 2:]).float()


class BoxFilter:
    """One row per stream. Pass the same track order each frame at 50 Hz."""

    def __init__(self, gain, temporal=True):
        self.gain = gain
        self.temporal = temporal
        self.level = None

    def reset(self, mask):
        if self.level is not None:
            self.ready = self.ready & ~mask[:, None]

    def __call__(self, box, visible):
        if box.ndim != 2 or box.shape[-1] != 4 or visible.shape != box.shape[:1]:
            raise ValueError("Expected N x 4 boxes and N visibility flags")
        if self.level is not None and self.level.shape[0] != len(box):
            raise ValueError("Stream count changed")
        wh = box[:, 2:] / self.gain
        if self.temporal:
            z = wh.clamp_min(1e-6).log()
            if self.level is None:
                self.level = torch.zeros_like(z)
                self.trend = torch.zeros_like(z)
                self.ready = torch.zeros_like(visible[:, None])
            # A damped local trend follows gradual size changes. Bound a single outlier's influence.
            pred = self.level + 0.90 * self.trend
            delta = (z - pred).clamp(-0.08, 0.08)
            active = visible[:, None] & self.ready
            self.level = torch.where(active, pred + 0.28 * delta, z)
            self.trend = torch.where(
                active, 0.90 * self.trend + 0.025 * delta, torch.zeros_like(z)
            )
            self.ready = visible[:, None].clone()
            wh = self.level.exp()
        return torch.cat((box[:, :2], wh), 1)


# (nominal camera gain, test gain, log-jitter sigma, probability of an outlier)
# The calibration split depends only on detector identity, never on test gain.
PROFILES = {
    "clean": ("nominal", (1.0, 1.0), 0.0, 0.0),
    "small": ("under", (0.9, 0.9), 0.0, 0.0),
    "large": ("over", (1.1, 1.1), 0.0, 0.0),
    "jitter": ("nominal", (1.0, 1.0), 0.05, 0.0),
    "outlier": ("nominal", (1.0, 1.0), 0.03, 0.05),
    "combined": ("under", (0.9, 0.9), 0.05, 0.03),
    "shift": ("under", (0.85, 0.85), 0.05, 0.03),
    "unseen": ("nominal", (0.9, 0.9), 0.05, 0.03),
    "aspect": ("aspect", (0.85, 1.05), 0.03, 0.03),
    "drift": ("nominal", (1.0, 1.0), 0.03, 0.0),
}
CAMERAS = {
    "nominal": (1.0, 1.0),
    "under": (0.9, 0.9),
    "over": (1.1, 1.1),
    "aspect": (0.85, 1.05),
}


def calibration(camera):
    # Offline image annotations, distinct from the held-out trajectory stream.
    g = torch.Generator().manual_seed(49001)
    ref = 0.04 + 0.09 * torch.rand(256, 2, generator=g)
    noise = 0.035 * torch.randn(256, 2, generator=g)
    noise[:12] += 0.35
    return fit_gain(ref * torch.tensor(CAMERAS[camera]) * noise.exp(), ref)


class Detector:
    def __init__(self, profile, seed, device):
        self.profile = profile
        self.rng = torch.Generator(device=device).manual_seed(seed + 47000)
        _, gain, self.sigma, self.prob = PROFILES[profile]
        self.gain = torch.tensor(gain, device=device)
        self.t = 0

    def sample(self, n):
        dev = self.gain.device
        eps = torch.randn(n, 3, generator=self.rng, device=dev)
        noise = self.sigma * (0.8 * eps[:, :1] + 0.6 * eps[:, 1:])
        q = torch.rand(n, 1, device=dev, generator=self.rng)
        spike = 0.3 * ((q < self.prob / 2).float() - (q > 1 - self.prob / 2).float())
        drift = (
            0.10 * math.sin(2 * math.pi * self.t / 500)
            if self.profile == "drift"
            else 0.0
        )
        self.t += 1
        return self.gain * (noise + spike + drift).exp()


class Panel:
    """All methods receive identical random multipliers for corresponding samples."""

    def __init__(self, profile, seed, n, device, gain=None):
        self.n = n
        self.detector = Detector(profile, seed, device)
        self.gain = (calibration(PROFILES[profile][0]) if gain is None else gain).to(
            device
        )
        self.filters = [
            BoxFilter(
                self.gain if m in ("combined", "calibrated") else 1.0,
                m in ("combined", "temporal"),
            )
            for m in METHODS
        ]

    def __call__(self, box, visible):
        if len(box) != self.n * len(METHODS):
            raise ValueError("Unpaired batch")
        factor = self.detector.sample(self.n)
        out = []
        for f, b, v in zip(self.filters, box.split(self.n), visible.split(self.n)):
            measured = torch.cat((b[:, :2], b[:, 2:] * factor), 1)
            out.append(f(measured, v))
        return torch.cat(out)
