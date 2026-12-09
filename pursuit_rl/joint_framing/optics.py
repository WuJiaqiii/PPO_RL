"""Synthetic camera mount, visibility scoring, and offline detector replay."""

from statistics import mean

import torch

from pursuit_rl.vision.detections import read_detection_features
from pursuit_rl.vision.framing import FramingBatch


class MountedCamera(FramingBatch):
    """Framing renderer with a read-only virtual mount orientation."""

    def __init__(self, *args, **kwargs):
        self.mount = None
        super().__init__(*args, **kwargs)

    def _observe(self):
        relative_pose = self.pose
        if self.mount is not None:
            self.pose = relative_pose + self.mount
        try:
            super()._observe()
        finally:
            self.pose = relative_pose


def frame_status(features, camera, margin):
    x, y, valid = features.unbind(-1)
    u = (x * camera.fx + camera.cx) / camera.width
    v = (y * camera.fy + camera.cy) / camera.height
    edge = torch.minimum(torch.minimum(u, 1 - u), torch.minimum(v, 1 - v))
    seen = valid > 0
    return seen, seen & (edge >= margin), torch.where(seen, edge, 0.0)


class FrameScore:
    def __init__(self, task, settings):
        zeros = task.pose.new_zeros(task.count)
        self.seen, self.inner, self.room = (zeros.clone() for _ in range(3))
        self.loss, self.longest = zeros.clone(), zeros.clone()
        self.settings = settings

    def update(self, task):
        seen, inner, room = frame_status(task.history[:, -1], task.camera, self.settings["edge_margin"])
        self.seen += seen
        self.inner += inner
        self.room += room
        self.loss = torch.where(seen, 0, self.loss + 1)
        self.longest = torch.maximum(self.longest, self.loss)

    def cases(self, task):
        seen = self.seen / task.steps
        inner = self.inner / task.steps
        room = self.room / self.seen.clamp_min(1)
        longest = self.longest * task.dt
        success = ((seen >= self.settings["min_visible"]) & (inner >= self.settings["min_inner"])
                   & (longest <= self.settings["max_loss_s"]))
        centers = [record["error_p95_deg"] for record in task.cases()]
        columns = [x.tolist() for x in (success, seen, inner, room, longest)]
        return [dict(success=bool(s), visible_fraction=v, inner_fraction=i,
                     mean_margin=m if v > 0 else None, longest_loss_s=l, error_p95_deg=e)
                for s, v, i, m, l, e in zip(*columns, centers)]


def replay_detector(stream, camera, margin, max_gap):
    samples = list(read_detection_features(stream, camera))
    if not samples:
        raise ValueError("The replay needs at least one detector record")
    features = torch.tensor([sample["actor_features"] for sample in samples])
    visible, inside, edges = (x.tolist() for x in frame_status(features, camera, margin))
    times = [sample["timestamp_s"] for sample in samples]
    seen_time = inner_time = lost_now = longest = 0.0
    gaps = 0
    for i, (left, right) in enumerate(zip(times, times[1:])):
        span = right - left
        known = min(span, max_gap)
        gap = span - known
        gaps += int(gap > 1e-9)
        if visible[i]:
            seen_time += known
            inner_time += known if inside[i] else 0.0
            lost_now = 0.0
        else:
            lost_now += known
        lost_now += gap
        longest = max(longest, lost_now)
    duration = times[-1] - times[0]
    return {"frames": len(samples), "visible_frames": sum(visible), "inner_frames": sum(inside),
            "duration_s": duration, "visible_time_fraction": seen_time / duration if duration else None,
            "inner_time_fraction": inner_time / duration if duration else None,
            "longest_unobserved_s": longest, "timing_gaps": gaps,
            "mean_detected_margin": mean([value for value, seen in zip(edges, visible) if seen]) if any(visible) else None,
            "rows": [dict(timestamp_s=t, visible=v, inside_margin=i, margin=e if v else None)
                     for t, v, i, e in zip(times, visible, inside, edges)]}
