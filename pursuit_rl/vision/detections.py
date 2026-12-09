"""Shared monocular detector interface for simulation and offline JSONL data."""

from dataclasses import dataclass
import json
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
        if type(self.width) is not int or type(self.height) is not int or min(self.width, self.height) < 1:
            raise ValueError("Camera dimensions must be positive integers")
        if not all(math.isfinite(x) for x in (self.fx, self.fy, self.cx, self.cy)):
            raise ValueError("Camera intrinsics must be finite")
        if min(self.fx, self.fy) <= 0 or not (0 <= self.cx < self.width and 0 <= self.cy < self.height):
            raise ValueError("Camera focal lengths or principal point are invalid")

    def features(self, pixels, detected):
        """Convert undistorted image centers to [x, y, valid]."""
        u, v = pixels.unbind(-1)
        valid = (detected & torch.isfinite(pixels).all(dim=-1)
                 & (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height))
        centered = torch.stack(((u - self.cx) / self.fx, (v - self.cy) / self.fy), dim=-1)
        centered = torch.where(valid[..., None], centered, 0.0)
        return torch.cat((centered, valid[..., None].to(centered.dtype)), dim=-1)


def read_detection_features(stream, camera):
    """Yield features in detector frame order without sim state or actuator output."""
    previous = float("-inf")
    for line_number, line in enumerate(stream, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            stamp = row["timestamp_s"]
            if (type(stamp) not in (float, int) or not math.isfinite(stamp) or stamp <= previous
                    or type(row["valid"]) is not bool):
                raise ValueError("timestamps must be finite and strictly increasing, with a Boolean valid field")
            valid = row["valid"]
            coordinates = (row["u_px"], row["v_px"]) if valid else (0.0, 0.0)
            if not all(type(x) in (int, float) and math.isfinite(x) for x in coordinates):
                raise ValueError("valid detections need two finite pixel coordinates")
            features = camera.features(torch.tensor(coordinates, dtype=torch.float32), torch.tensor(valid))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid detection on JSONL line {line_number}: {error}") from error
        previous = stamp
        yield {"timestamp_s": stamp, "actor_features": features.tolist()}
