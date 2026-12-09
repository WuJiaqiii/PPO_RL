"""Monocular target detection for visual rendezvous.

The detector returns only image-space observables: normalized bearing
(``x/fx``, ``y/fy``), apparent angular size, and a validity flag.  It never
returns the target's world position or velocity.  Range is recoverable only
because the cooperative target has a known physical size; this is exactly the
information a monocular detector provides when the target class is known.
"""

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def __post_init__(self):
        if type(self.width) is not int or type(self.height) is not int:
            raise ValueError("Camera dimensions must be integers")
        if min(self.width, self.height) < 1:
            raise ValueError("Camera dimensions must be positive")
        if not all(
            type(value) in (int, float) and math.isfinite(value)
            for value in (self.fx, self.fy, self.cx, self.cy)
        ):
            raise ValueError("Camera intrinsics must be finite")
        if min(self.fx, self.fy) <= 0:
            raise ValueError("Camera focal lengths must be positive")
        if not (0 <= self.cx < self.width and 0 <= self.cy < self.height):
            raise ValueError("Principal point must lie inside the image")

    def features(self, pixels, detected):
        """Convert pixels to ``[x/fx, y/fy, valid]`` (branch-compatible helper)."""
        u, v = pixels.unbind(-1)
        valid = (
            detected
            & torch.isfinite(pixels).all(dim=-1)
            & (u >= 0)
            & (u < self.width)
            & (v >= 0)
            & (v < self.height)
        )
        centered = torch.stack(
            ((u - self.cx) / self.fx, (v - self.cy) / self.fy), dim=-1
        )
        centered = torch.where(valid[..., None], centered, 0.0)
        return torch.cat((centered, valid[..., None].to(centered.dtype)), dim=-1)


def world_to_body(relative_world, rotation):
    """Map a world-frame vector into the body frame.

    ``rotation`` has body axes as its columns (body -> world), matching the
    archived flight plant.  Returns ``R^T r`` with the same leading shape.
    """
    if relative_world.shape[-1] != 3 or rotation.shape[-2:] != (3, 3):
        raise ValueError("Expected (..., 3) vectors and (..., 3, 3) rotations")
    return torch.matmul(rotation.transpose(-1, -2), relative_world.unsqueeze(-1)).squeeze(-1)


def detection_features(
    camera,
    relative_body,
    target_size_m,
    noise_px=0.0,
    dropout=0.0,
    generator=None,
):
    """Project a body-frame target position through a forward camera.

    Returns ``(features, valid)`` where features are
    ``[u/fx, v/fy, target_size/range, valid]``.  Invalid detections are zeroed
    so that the actor sees a neutral vector plus a zero validity flag.
    """
    if relative_body.shape[-1] != 3:
        raise ValueError("Target position must be a (..., 3) body-frame vector")
    if not (target_size_m > 0 and math.isfinite(target_size_m)):
        raise ValueError("Target size must be finite and positive")
    if not (noise_px >= 0 and math.isfinite(noise_px)):
        raise ValueError("Detection noise must be finite and nonnegative")
    if not (0 <= dropout <= 1):
        raise ValueError("Dropout probability must lie in [0, 1]")

    depth = relative_body[..., 0]
    safe_depth = depth.clamp_min(1e-6)
    u = camera.fx * relative_body[..., 1] / safe_depth + camera.cx
    v = camera.fy * relative_body[..., 2] / safe_depth + camera.cy
    finite = torch.isfinite(u) & torch.isfinite(v)
    valid = (depth > 0.05) & finite

    if noise_px:
        u = u + torch.randn(u.shape, generator=generator, device=u.device) * noise_px
        v = v + torch.randn(v.shape, generator=generator, device=v.device) * noise_px

    valid = (
        valid
        & (u >= 0)
        & (u < camera.width)
        & (v >= 0)
        & (v < camera.height)
    )
    if dropout:
        valid = valid & ~(
            torch.rand(valid.shape, generator=generator, device=valid.device) < dropout
        )

    horizontal = (u - camera.cx) / camera.fx
    vertical = (v - camera.cy) / camera.fy
    # Known target class => apparent angular size is a range proxy.  Clamp only
    # to keep the feature bounded very close to the target; the detector's
    # validity flag still reflects the image projection.
    apparent = (target_size_m / depth.clamp_min(0.05)).clamp_max(4.0)
    features = torch.stack(
        (horizontal, vertical, apparent, valid.to(horizontal.dtype)), dim=-1
    )
    features = torch.where(valid[..., None], features, torch.zeros_like(features))
    return features, valid
