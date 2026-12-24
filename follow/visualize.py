"""Episode recording and visualization for the fixed-wing capture benchmark.

The AirLib backend is headless: it returns target projections, not rendered
images.  The camera video here is therefore a *synthetic first-person camera
projection* generated from the simulated camera pose, focal length, target size
and gimbal angles.  It is useful for checking what the controller/gimbal sees,
but it is not an Unreal/TurboPixel image and the frames are labelled as such.
"""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image, ImageDraw, ImageFont

from .capture import CaptureCampaign, make_capture_flight


DARK_BG = (8, 12, 18)
DARK_HEX = "#080c12"
AX_HEX = "#0c121a"
LEGEND_HEX = "#141c26"
EDGE_HEX = "#465569"
CYAN = (40, 220, 235)
ORANGE = (255, 165, 60)
RED = (255, 85, 70)
GREEN = (70, 235, 140)
WHITE = (235, 240, 245)
MUTED = (150, 165, 180)
CYAN_HEX = "#28dceb"
ORANGE_HEX = "#ffa53c"
WHITE_HEX = "#ebf0f5"
GREEN_HEX = "#46eb8c"
RED_HEX = "#ff5546"
MUTED_HEX = "#96a5b4"
GRID_HEX = "#3c4b5f"
SPINE_HEX = "#556478"
LINE_HEX = "#506073"


def _to_np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _font(size):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _camera_rotation(mode, own_rot, camera_body_rot, target, own_pos):
    """Camera-to-world rotation; camera x/y/z = forward/right/down (NED)."""
    if mode == "world":
        return np.eye(3)
    if mode == "body":
        return own_rot
    if mode == "gimbal_servo":
        return own_rot @ camera_body_rot
    # Ideal gimbal: camera points at the target, target is image-centred.
    x = target - own_pos
    x = x / max(float(np.linalg.norm(x)), 1e-9)
    up = np.array([0.0, 0.0, -1.0])
    y = np.cross(x, up)
    if np.linalg.norm(y) < 1e-5:
        y = own_rot[:, 1]
    y = y / max(float(np.linalg.norm(y)), 1e-9)
    z = np.cross(x, y)
    return np.stack((x, y, z), axis=1)


def record_episode(c, seed, family, profile, depth, device="cpu", max_seconds=30.0):
    """Run one capture episode and return dense telemetry for visualization."""
    c = dict(c)
    c["campaign"] = dict(c["campaign"])
    c["campaign"]["families"] = [family]
    c["campaign"]["unseen"] = []
    c["long_range"] = dict(c["long_range"])
    c["long_range"]["samples"] = 1
    blocks = [("fixed", profile, float(depth))]
    e = CaptureCampaign(c, blocks, int(seed), device, "test")
    flight = make_capture_flight(c, e)

    camera = c["world"]["camera"]
    camera_mode = e.camera_mode
    dt = float(e.dt)
    res = c["world"]["camera"].get("resolution", [1920, 1080])
    res_w, res_h = float(res[0]), float(res[1])
    focal = float(camera["focal_px"])
    fx, fy = focal / res_w, focal / res_h
    target_size = float(camera["target_m"])

    keys = (
        "tick", "time", "own", "target", "own_vel", "own_rot", "own_rate",
        "thrust", "range", "visible", "fov_margin", "box", "speed_des",
        "gimbal_pan", "gimbal_tilt", "gimbal_pan_rate", "gimbal_tilt_rate",
        "capture", "R_cam", "own_speed", "target_speed",
    )
    rec = {k: [] for k in keys}

    def add(tick, captured, R_cam_override=None):
        own = _to_np(e.u.pos[0])
        target = _to_np(e.ref[0]) + np.array([float(e.gap[0]), 0.0, 0.0])
        own_rot = _to_np(e.u.rot[0])
        R_cam = R_cam_override
        if R_cam is None:
            R_cam = _camera_rotation(
                camera_mode, own_rot, _to_np(e.camera_body_rot[0]), target, own
            )
        rec["tick"].append(tick)
        rec["time"].append(tick * dt)
        rec["own"].append(own)
        rec["target"].append(target)
        rec["own_vel"].append(_to_np(e.u.vel[0]))
        rec["own_rot"].append(own_rot)
        rec["own_rate"].append(_to_np(e.u.rate[0]))
        rec["thrust"].append(float(e.u.thrust[0]))
        rec["range"].append(float(e.range[0]))
        rec["visible"].append(bool(e.visible[0]))
        rec["fov_margin"].append(float(e.fov_margin[0]))
        rec["box"].append(_to_np(e.box[0]))
        rec["speed_des"].append(float(flight.speed_des[0]))
        rec["gimbal_pan"].append(float(e.gimbal_pan_angle[0]))
        rec["gimbal_tilt"].append(float(e.gimbal_tilt_angle[0]))
        rec["gimbal_pan_rate"].append(float(e.gimbal_pan_rate[0]))
        rec["gimbal_tilt_rate"].append(float(e.gimbal_tilt_rate[0]))
        rec["capture"].append(bool(captured))
        rec["R_cam"].append(R_cam)
        rec["own_speed"].append(float(e.u.vel[0].norm()))
        rec["target_speed"].append(0.0)

    add(0, False)
    captured = False
    bad = False
    timed_out = False
    max_ticks = min(int(e.horizon), int(max(1.0, max_seconds) / dt))
    for tick in range(1, max_ticks + 1):
        _, bad_t, timeout_t, cap_t = flight.step()
        captured = bool(cap_t[0])
        bad = bool(bad_t[0])
        timed_out = bool(timeout_t[0])
        add(tick, captured)
        if captured or bad or timed_out:
            break

    for k in ("own", "target", "own_vel", "own_rot", "own_rate", "R_cam"):
        rec[k] = np.asarray(rec[k])
    for k in ("box",):
        rec[k] = np.asarray(rec[k])
    for k in ("time", "thrust", "range", "fov_margin", "speed_des",
              "gimbal_pan", "gimbal_tilt", "gimbal_pan_rate", "gimbal_tilt_rate",
              "own_speed", "target_speed"):
        rec[k] = np.asarray(rec[k], dtype=float)

    t = rec["time"]
    if len(t) >= 2:
        tv = np.gradient(rec["target"], t, axis=0)
        rec["target_speed"] = np.linalg.norm(tv, axis=1)
    rec["capture"] = np.asarray(rec["capture"], dtype=bool)
    rec["visible"] = np.asarray(rec["visible"], dtype=bool)
    rec["tilt_deg"] = np.degrees(np.arccos(np.clip(rec["own_rot"][:, 2, 2], -1.0, 1.0)))
    rec["dt"] = dt
    rec["fx"], rec["fy"] = fx, fy
    rec["res_w"], rec["res_h"] = res_w, res_h
    rec["target_size"] = target_size
    rec["camera_mode"] = camera_mode
    rec["seed"] = int(seed)
    rec["family"] = family
    rec["profile"] = profile
    rec["depth"] = float(depth)
    rec["capture_radius"] = float(c.get("capture", {}).get("radius_m", 1.0))
    rec["algorithm"] = c.get("algorithm", "B33")

    # Specific-force load factor from AirLib velocity (finite difference).
    if len(t) >= 3:
        acc = np.gradient(rec["own_vel"], dt, axis=0)
        sf = acc - np.array([0.0, 0.0, 9.81])
        rec["load_total"] = np.linalg.norm(sf, axis=1) / 9.81
        rec["load_body"] = np.einsum("nji,nj->ni", rec["own_rot"], sf) / 9.81
        rec["load_normal"] = -rec["load_body"][:, 2]
        rec["load_lateral"] = rec["load_body"][:, 1]
        rec["load_longitudinal"] = rec["load_body"][:, 0]
    else:
        z = np.zeros(len(t))
        rec["load_total"] = z
        rec["load_body"] = np.zeros((len(t), 3))
        rec["load_normal"] = z
        rec["load_lateral"] = z
        rec["load_longitudinal"] = z

    valid_vis = rec["visible"]
    nominal_target_speed = float(c.get("campaign", {}).get("target_speed_mps", 100.0))
    own_speed = rec["own_speed"]
    if len(own_speed):
        reach = np.flatnonzero(own_speed >= nominal_target_speed * 0.98)
        time_to_target = float(t[reach[0]]) if len(reach) else None
        reach105 = np.flatnonzero(own_speed >= 105.0)
        time_to_105 = float(t[reach105[0]]) if len(reach105) else None
        accel = np.gradient(own_speed, dt) if len(own_speed) >= 2 else np.zeros_like(own_speed)
        max_accel = float(np.max(accel))
        cap_speed = float(own_speed[int(np.flatnonzero(rec["capture"])[0])]) if rec["capture"].any() else None
    else:
        time_to_target = time_to_105 = max_accel = cap_speed = None
    summary = {
        "seed": int(seed),
        "family": family,
        "profile": profile,
        "depth": float(depth),
        "camera_mode": camera_mode,
        "algorithm": c.get("algorithm", "B33"),
        "capture_radius_m": float(c.get("capture", {}).get("radius_m", 1.0)),
        "target_speed_mps": float(c.get("campaign", {}).get("target_speed_mps", 100.0)),
        "initial_speed_mps": c.get("campaign", {}).get("initial_speed_mps"),
        "initial_attitude_deg": c.get("campaign", {}).get("initial_attitude_deg", [0, 0, 0]),
        "captured": bool(captured),
        "bad": bool(bad),
        "timed_out": bool(timed_out),
        "ticks": int(len(t)),
        "seconds": float(t[-1]) if len(t) else 0.0,
        "capture_time_s": float(t[-1]) if captured and len(t) else None,
        "min_range_m": float(np.min(rec["range"])),
        "max_speed_mps": float(np.max(rec["own_speed"])),
        "max_accel_mps2": max_accel,
        "time_to_nominal_target_speed_s": time_to_target,
        "time_to_105_mps_s": time_to_105,
        "speed_at_capture_mps": cap_speed,
        "max_target_speed_mps": float(np.max(rec["target_speed"])),
        "max_load_g": float(np.max(rec["load_total"])),
        "max_normal_load_g": float(np.max(rec["load_normal"])),
        "max_tilt_deg": float(np.max(rec["tilt_deg"])),
        "min_fov_margin": float(np.min(rec["fov_margin"])),
        "visible_fraction": float(np.mean(valid_vis)) if len(valid_vis) else 0.0,
    }
    return rec, summary


def _project(target, own, R, target_size, fx, fy, W, H):
    rel = R.T @ (target - own)
    x = float(rel[0])
    if x <= 2e-4:
        return None
    u = 0.5 + fx * rel[1] / x
    v = 0.5 + fy * rel[2] / x
    w = fx * target_size / x
    h = fy * target_size / x
    return u * W, v * H, 0.5 * w * W, 0.5 * h * H, w * W, h * H


def _draw_dashed_line(draw, p0, p1, fill, width=1, dash=8):
    x0, y0 = p0
    x1, y1 = p1
    length = math.hypot(x1 - x0, y1 - y0)
    if length <= 0:
        return
    n = max(1, int(length / dash))
    for i in range(0, n, 2):
        t0, t1 = i / n, min(1.0, (i + 1) / n)
        draw.line(
            [x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0,
             x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1],
            fill=fill, width=width,
        )


def _text(draw, xy, text, font, fill=WHITE, shadow=True):
    if shadow:
        draw.text((xy[0] + 2, xy[1] + 2), text, font=font, fill=(0, 0, 0))
    draw.text(xy, text, font=font, fill=fill)


def camera_frame(rec, index, size=(960, 540)):
    """Render one synthetic first-person camera frame with HUD."""
    W, H = int(size[0]), int(size[1])
    mode = rec["camera_mode"]
    R = rec["R_cam"][index]
    own = rec["own"][index]
    target = rec["target"][index]
    fx, fy = rec["fx"], rec["fy"]
    target_size = rec["target_size"]
    u = (np.arange(W, dtype=np.float32) + 0.5) / W
    v = (np.arange(H, dtype=np.float32) + 0.5) / H
    U, V = np.meshgrid(u, v)
    z_world = R[2, 0] + R[2, 1] * (U - 0.5) / fx + R[2, 2] * (V - 0.5) / fy
    ground = z_world > 0.0
    # Sky and ground gradients (daylight, synthetic).
    sky_top = np.array([24, 48, 80], dtype=np.float32)
    sky_hor = np.array([165, 195, 220], dtype=np.float32)
    gnd_hor = np.array([105, 96, 78], dtype=np.float32)
    gnd_bot = np.array([32, 42, 34], dtype=np.float32)
    sky = sky_top[None, None, :] * (1 - V[..., None]) + sky_hor[None, None, :] * V[..., None]
    gs = np.clip((V - 0.35) / 0.65, 0.0, 1.0)
    gnd = gnd_hor[None, None, :] * (1 - gs[..., None]) + gnd_bot[None, None, :] * gs[..., None]
    img = np.where(ground[..., None], gnd, sky)
    haze = np.exp(-(z_world / 0.028) ** 2)
    img = img * (1 - 0.35 * haze[..., None]) + np.array([190, 200, 205]) * (0.35 * haze[..., None])
    img = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")
    draw = ImageDraw.Draw(img)

    # A sparse ground grid gives the camera view depth.
    def project_point(p):
        rel = R.T @ (p - own)
        if rel[0] <= 2.0:
            return None
        return (0.5 + fx * rel[1] / rel[0]) * W, (0.5 + fy * rel[2] / rel[0]) * H

    ground_z = 0.0
    span = 1800.0
    spacing = 200.0
    cx = math.floor(own[0] / spacing) * spacing
    cy = math.floor(own[1] / spacing) * spacing
    for x in np.arange(cx - span, cx + span + spacing, spacing):
        last = None
        for y in np.linspace(cy - span, cy + span, 61):
            p = project_point(np.array([x, y, ground_z]))
            if last is not None and p is not None:
                if (-1 <= last[0] <= W + 1 and -1 <= last[1] <= H + 1) or (
                    -1 <= p[0] <= W + 1 and -1 <= p[1] <= H + 1
                ):
                    draw.line([last, p], fill=(82, 98, 84), width=1)
            last = p
    for y in np.arange(cy - span, cy + span + spacing, spacing):
        last = None
        for x in np.linspace(cx - span, cx + span, 61):
            p = project_point(np.array([x, y, ground_z]))
            if last is not None and p is not None:
                if (-1 <= last[0] <= W + 1 and -1 <= last[1] <= H + 1) or (
                    -1 <= p[0] <= W + 1 and -1 <= p[1] <= H + 1
                ):
                    draw.line([last, p], fill=(82, 98, 84), width=1)
            last = p

    # Target and the (jittered) observed box.
    proj = _project(target, own, R, target_size, fx, fy, W, H)
    visible = bool(rec["visible"][index])
    if proj is not None:
        tu, tv, tr, _, tw, th = proj
        if -max(tw, th) < tu < W + max(tw, th) and -max(tw, th) < tv < H + max(tw, th):
            radius = max(3.0, float(tr))
            draw.ellipse(
                [tu - radius, tv - radius, tu + radius, tv + radius],
                fill=(255, 80, 55)
                if visible else (150, 90, 80),
                outline=(255, 225, 205),
                width=max(1, int(round(radius / 18))),
            )
            if visible:
                _text(draw, (tu + radius + 8, tv - 16), "TGT", _font(max(12, int(H * 0.028))), fill=GREEN)
        # Observed bounding box (green corner brackets).
        box = rec["box"][index]
        x0 = (box[0] - box[2] / 2) * W
        y0 = (box[1] - box[3] / 2) * H
        x1 = (box[0] + box[2] / 2) * W
        y1 = (box[1] + box[3] / 2) * H
        if visible:
            arm = max(8.0, min(30.0, 0.22 * min(abs(x1 - x0), abs(y1 - y0))))
            col = (80, 235, 150)
            for xn, yn, sx, sy in ((x0, y0, 1, 1), (x1, y0, -1, 1),
                                   (x0, y1, 1, -1), (x1, y1, -1, -1)):
                draw.line([(xn, yn), (xn + sx * arm, yn)], fill=col, width=2)
                draw.line([(xn, yn), (xn, yn + sy * arm)], fill=col, width=2)

    # HUD.
    f_small = _font(max(12, int(H * 0.023)))
    f_med = _font(max(14, int(H * 0.029)))
    f_big = _font(max(18, int(H * 0.043)))
    f_title = _font(max(16, int(H * 0.034)))
    draw.rectangle([0, 0, W, int(H * 0.11)], fill=(8, 13, 20))
    draw.rectangle([0, H - int(H * 0.135), W, H], fill=(8, 13, 20))
    _text(draw, (18, 8), f"{rec.get('algorithm', 'B33')} FIXED-WING CAPTURE", f_title, fill=CYAN)
    _text(draw, (18, int(H * 0.058)), f"{mode} | {rec['family']} | {rec['profile']} {int(rec['depth'])} m", f_small)
    _text(draw, (W - 150, 14), f"t = {rec['time'][index]:4.1f} s", f_med, fill=WHITE)
    reticle = (W // 2, H // 2)
    draw.line([(reticle[0] - 14, reticle[1]), (reticle[0] + 14, reticle[1])], fill=(180, 220, 220), width=1)
    draw.line([(reticle[0], reticle[1] - 14), (reticle[0], reticle[1] + 14)], fill=(180, 220, 220), width=1)
    y0 = H - int(H * 0.122)
    pan = math.degrees(rec["gimbal_pan"][index])
    tilt = math.degrees(rec["gimbal_tilt"][index])
    _text(draw, (18, y0), f"speed {rec['own_speed'][index]:5.1f} m/s   target {rec['target_speed'][index]:5.1f} m/s   desired {rec['speed_des'][index]:5.1f}", f_med, fill=WHITE)
    _text(draw, (18, y0 + 26), f"range {rec['range'][index]:6.2f} m   FOV margin {rec['fov_margin'][index]:+.2f}   pan {pan:+6.1f}°   tilt {tilt:+5.1f}°", f_small)
    _text(draw, (W - 290, y0), f"TGT {'VISIBLE' if visible else 'LOST'}", f_med, fill=GREEN if visible else RED)
    _text(draw, (W - 290, y0 + 26), "synthetic camera projection", f_small, fill=MUTED)
    if rec["capture"][index]:
        draw.rectangle([0, 0, W - 1, H - 1], outline=GREEN, width=6)
        _text(draw, (W // 2 - 75, H // 2 - 90), "CAPTURE", f_big, fill=GREEN)
    elif not visible:
        draw.rectangle([0, 0, W - 1, H - 1], outline=RED, width=3)
        _text(draw, (W // 2 - 55, H // 2 + 35), "TARGET LOST", f_med, fill=RED)
    return img


def sample_indices(rec, fps):
    stride = max(1, int(round((1.0 / fps) / rec["dt"])))
    idx = list(range(0, len(rec["time"]), stride))
    if idx[-1] != len(rec["time"]) - 1:
        idx.append(len(rec["time"]) - 1)
    return idx


def save_mp4(frames, path, fps):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not frames:
        raise ValueError("no frames to encode")
    with tempfile.TemporaryDirectory() as td:
        for i, f in enumerate(frames):
            f.convert("RGB").save(Path(td) / f"frame_{i:05d}.png")
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
                "-i", str(Path(td) / "frame_%05d.png"), "-c:v", "libx264",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
            ],
            check=True,
        )


def save_gif(frames, path, fps, size=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for f in frames:
        im = f.convert("RGB")
        if size is not None:
            im = im.resize(size, Image.Resampling.LANCZOS)
        out.append(im)
    if not out:
        raise ValueError("no frames for gif")
    out[0].save(
        path, save_all=True, append_images=out[1:], duration=max(1, int(1000 / fps)),
        loop=0, optimize=True, disposal=2,
    )


def _plot_style(ax):
    ax.set_facecolor(AX_HEX)
    ax.grid(color=GRID_HEX, alpha=0.35, linewidth=0.7)
    for s in ax.spines.values():
        s.set_color(SPINE_HEX)


def plot_speed(rec, path):
    t = rec["time"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), dpi=140, sharex=True)
    fig.patch.set_facecolor(DARK_HEX)
    _plot_style(ax1)
    _plot_style(ax2)
    ax1.plot(t, rec["own_speed"], color=CYAN_HEX, lw=2.0, label="follower speed")
    ax1.plot(t, rec["target_speed"], color=ORANGE_HEX, lw=1.8, label="target speed (true)")
    ax1.plot(t[1:], rec["speed_des"][1:], color=WHITE_HEX, lw=1.0, ls="--", alpha=0.75, label="desired speed")
    ax1.set_ylabel("speed (m/s)", color=WHITE_HEX)
    ax1.set_title("Full-flight speed profile", color=WHITE_HEX, fontsize=14)
    ax1.legend(loc="upper right", facecolor=LEGEND_HEX, edgecolor=EDGE_HEX, labelcolor=WHITE_HEX)
    ax2.plot(t, rec["range"], color=GREEN_HEX, lw=1.8, label="target range")
    ax2.set_ylabel("range (m)", color=WHITE_HEX)
    ax2.set_xlabel("time (s)", color=WHITE_HEX)
    ax2.legend(loc="upper right", facecolor=LEGEND_HEX, edgecolor=EDGE_HEX, labelcolor=WHITE_HEX)
    for ax in (ax1, ax2):
        ax.tick_params(colors=WHITE_HEX)
        if rec["capture"].any():
            cidx = np.flatnonzero(rec["capture"])[0]
            ax.axvline(t[cidx], color=GREEN_HEX, lw=1.3, ls=":", alpha=0.9)
            ax.text(t[cidx], ax.get_ylim()[1], " capture", color=GREEN_HEX, va="top", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_load(rec, path):
    t = rec["time"]
    fig, ax = plt.subplots(figsize=(12, 5), dpi=140)
    fig.patch.set_facecolor(DARK_HEX)
    _plot_style(ax)
    ax.plot(t, rec["load_total"], color=WHITE_HEX, lw=2.0, label="total |n|")
    ax.plot(t, rec["load_normal"], color=CYAN_HEX, lw=1.8, label="normal n_z")
    ax.plot(t, rec["load_lateral"], color=ORANGE_HEX, lw=1.2, label="lateral n_y")
    ax.set_xlabel("time (s)", color=WHITE_HEX)
    ax.set_ylabel("load factor (g)", color=WHITE_HEX)
    ax.set_title("Load factor from AirLib velocity (specific force / g)", color=WHITE_HEX, fontsize=14)
    ax.legend(loc="upper right", facecolor=LEGEND_HEX, edgecolor=EDGE_HEX, labelcolor=WHITE_HEX)
    ax.tick_params(colors=WHITE_HEX)
    if rec["capture"].any():
        ax.axvline(t[np.flatnonzero(rec["capture"])[0]], color=GREEN_HEX, lw=1.3, ls=":")
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def _setup_3d(ax, rank):
    ax.set_facecolor(DARK_HEX)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.label.set_color(WHITE_HEX)
        axis.set_tick_params(colors=WHITE_HEX, labelsize=7, pad=0)
        axis.set_pane_color((0.04, 0.06, 0.09, 1.0))
        axis.line.set_color(LINE_HEX)
    ax.set_proj_type("ortho")
    ax.view_init(elev=30, azim=-64)
    ax.set_xlabel("X (m)", labelpad=2)
    ax.set_ylabel("Y (m)", labelpad=2)
    ax.set_zlabel("Alt (m)", labelpad=5)
    ax.zaxis.set_rotate_label(False)
    ax.yaxis.set_rotate_label(False)
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax.yaxis.set_major_locator(plt.MaxNLocator(4))
    ax.zaxis.set_major_locator(plt.MaxNLocator(4))
    ax.set_title(f"3D trajectory  [{rank}]", color=WHITE_HEX, fontsize=12, pad=2)


def render_3d_frames(rec, fps, size=(1500, 650)):
    """Render two 3D panels: full world trajectory and follower-relative trace."""
    idxs = sample_indices(rec, fps)
    target = rec["target"]
    own = rec["own"]
    alt_t = -target[:, 2]
    alt_o = -own[:, 2]
    xmin = min(target[:, 0].min(), own[:, 0].min()) - 30
    xmax = max(target[:, 0].max(), own[:, 0].max()) + 30
    ymin = min(target[:, 1].min(), own[:, 1].min()) - 30
    ymax = max(target[:, 1].max(), own[:, 1].max()) + 30
    zmin = min(alt_t.min(), alt_o.min()) - 25
    zmax = max(alt_t.max(), alt_o.max()) + 25
    rel = own - target
    rel_alt = -rel[:, 2]
    radius = float(rec.get("capture_radius", 1.0))
    rmax = max(3.0, min(15.0, 12.0 * radius))
    cidx = int(np.flatnonzero(rec["capture"])[0]) if rec["capture"].any() else None
    W, H = size
    fig = plt.figure(figsize=(W / 100.0, H / 100.0), dpi=100)
    fig.patch.set_facecolor(DARK_HEX)
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    axr = fig.add_subplot(1, 2, 2, projection="3d")
    frames = []
    theta = np.linspace(0, 2 * np.pi, 18)
    phi = np.linspace(0, np.pi, 9)
    sx = np.outer(np.cos(theta), np.sin(phi))
    sy = np.outer(np.sin(theta), np.sin(phi))
    sz = np.outer(np.ones_like(theta), np.cos(phi))
    for j in idxs:
        for a in (ax, axr):
            a.clear()
            _setup_3d(a, f"t={rec['time'][j]:.1f}s")
        # Full world trajectory.
        ax.plot(target[:, 0], target[:, 1], alt_t, color=(1.0, 0.40, 0.25), lw=0.9, alpha=0.22)
        ax.plot(own[:, 0], own[:, 1], alt_o, color=(0.2, 0.85, 0.95), lw=0.9, alpha=0.20)
        ax.plot(target[: j + 1, 0], target[: j + 1, 1], alt_t[: j + 1], color=(1.0, 0.40, 0.25), lw=2.0, label="target")
        ax.plot(own[: j + 1, 0], own[: j + 1, 1], alt_o[: j + 1], color=(0.2, 0.85, 0.95), lw=2.0, label="follower")
        ax.scatter(target[j, 0], target[j, 1], alt_t[j], color=(1.0, 0.35, 0.2), s=58, depthshade=False)
        ax.scatter(own[j, 0], own[j, 1], alt_o[j], color=(0.15, 0.95, 1.0), s=42, depthshade=False)
        if cidx is not None and j >= cidx:
            ax.scatter(target[cidx, 0], target[cidx, 1], alt_t[cidx], color=(0.3, 1.0, 0.55), s=130, marker="*", depthshade=False)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_zlim(zmin, zmax)
        ax.set_box_aspect((max(xmax - xmin, 1), max(ymax - ymin, 1), max(zmax - zmin, 1) * 2.5))
        ax.set_title(f"Full world trajectory [t={rec['time'][j]:.1f}s]", color=WHITE_HEX, fontsize=12, pad=2)
        ax.legend(loc="upper right", facecolor=LEGEND_HEX, edgecolor=EDGE_HEX, labelcolor=WHITE_HEX, fontsize=8, framealpha=0.8)

        # Relative (follower - target) view; target at origin and 1 m capture sphere.
        axr.plot(rel[:, 0], rel[:, 1], rel_alt, color=(0.2, 0.85, 0.95), lw=1.0, alpha=0.22)
        axr.plot(rel[: j + 1, 0], rel[: j + 1, 1], rel_alt[: j + 1], color=(0.2, 0.85, 0.95), lw=1.8)
        axr.plot_wireframe(sx * radius, sy * radius, sz * radius, color=GREEN_HEX, lw=0.55, alpha=0.7)
        axr.scatter(0, 0, 0, color=(1.0, 0.35, 0.2), s=55, depthshade=False)
        axr.scatter(rel[j, 0], rel[j, 1], rel_alt[j], color=(0.15, 0.95, 1.0), s=38, depthshade=False)
        axr.set_xlim(-rmax, rmax)
        axr.set_ylim(-rmax, rmax)
        axr.set_zlim(-rmax, rmax)
        axr.set_box_aspect((1, 1, 1))
        axr.set_title(f"Terminal relative view (clipped ±{rmax:g} m, {radius:g} m sphere)", color=WHITE_HEX, fontsize=12, pad=2)
        axr.text2D(
            0.02, 0.02,
            f"relative range {np.linalg.norm(rel[j]):.2f} m",
            transform=axr.transAxes, color=WHITE_HEX, fontsize=8,
        )
        ax.text2D(0.02, 0.02, f"follower {rec['own_speed'][j]:.1f} m/s | target {rec['target_speed'][j]:.1f} m/s",
                  transform=ax.transAxes, color=WHITE_HEX, fontsize=8)
        fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.93, wspace=0.12)
        fig.canvas.draw()
        arr = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        frames.append(Image.fromarray(arr))
    plt.close(fig)
    return frames


def camera_contact_sheet(frames, picks, times, path, cols=4):
    picks = list(picks)[:cols * 2]
    times = list(times)[:cols * 2]
    if not picks:
        return
    thumbs = [frames[i].resize((480, 270), Image.Resampling.LANCZOS) for i in picks]
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 480, rows * 300), DARK_BG)
    draw = ImageDraw.Draw(sheet)
    font = _font(18)
    for k, (im, tv) in enumerate(zip(thumbs, times)):
        x = (k % cols) * 480
        y = (k // cols) * 300
        sheet.paste(im, (x, y))
        draw.text((x + 10, y + 274), f"t = {tv:.2f} s", font=font, fill=WHITE)
    sheet.save(path)


def make_dashboard(rec, camera_img, speed_png, load_png, path):
    """Simple 2x2 mission dashboard."""
    fig = plt.figure(figsize=(17, 10), dpi=130, facecolor=DARK_HEX)
    gs = GridSpec(2, 2, figure=fig, hspace=0.18, wspace=0.08)
    target = rec["target"]
    own = rec["own"]
    alt_t = -target[:, 2]
    alt_o = -own[:, 2]
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    _setup_3d(ax, "mission")
    ax.plot(target[:, 0], target[:, 1], alt_t, color=(1.0, 0.40, 0.25), lw=1.2, alpha=0.4)
    ax.plot(own[:, 0], own[:, 1], alt_o, color=(0.2, 0.85, 0.95), lw=1.4, alpha=0.4)
    ax.scatter(own[-1, 0], own[-1, 1], alt_o[-1], color=(0.15, 0.95, 1.0), s=30)
    ax.scatter(target[-1, 0], target[-1, 1], alt_t[-1], color=(1.0, 0.35, 0.2), s=40)
    ax.set_box_aspect((
        max(target[:, 0].max() - target[:, 0].min(), own[:, 0].max() - own[:, 0].min(), 1),
        max(target[:, 1].max() - target[:, 1].min(), own[:, 1].max() - own[:, 1].min(), 1),
        max(alt_t.max() - alt_t.min(), alt_o.max() - alt_o.min(), 1),
    ))
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(camera_img)
    ax2.axis("off")
    ax2.set_title("Camera / gimbal first-person projection", color=WHITE_HEX, fontsize=13)
    ax3 = fig.add_subplot(gs[1, 0])
    im = plt.imread(speed_png)
    ax3.imshow(im)
    ax3.axis("off")
    ax4 = fig.add_subplot(gs[1, 1])
    im2 = plt.imread(load_png)
    ax4.imshow(im2)
    ax4.axis("off")
    fig.suptitle(
        f"{rec.get('algorithm', 'B33')} fixed-wing {rec.get('capture_radius', 1.0):g} m capture — mission overview",
        color=WHITE_HEX, fontsize=18,
    )
    fig.savefig(path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def write_telemetry(rec, summary, path):
    import csv

    columns = [
        "time", "own_x", "own_y", "own_z", "target_x", "target_y", "target_z",
        "own_vx", "own_vy", "own_vz", "target_speed", "range", "visible",
        "fov_margin", "speed_des", "gimbal_pan_deg", "gimbal_tilt_deg",
        "load_total_g", "load_normal_g", "load_lateral_g", "capture",
    ]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for i in range(len(rec["time"])):
            w.writerow([
                f"{rec['time'][i]:.4f}",
                *[f"{v:.4f}" for v in rec["own"][i]],
                *[f"{v:.4f}" for v in rec["target"][i]],
                *[f"{v:.4f}" for v in rec["own_vel"][i]],
                f"{rec['target_speed'][i]:.4f}",
                f"{rec['range'][i]:.4f}",
                int(rec["visible"][i]),
                f"{rec['fov_margin'][i]:.4f}",
                f"{rec['speed_des'][i]:.4f}",
                f"{math.degrees(rec['gimbal_pan'][i]):.3f}",
                f"{math.degrees(rec['gimbal_tilt'][i]):.3f}",
                f"{rec['load_total'][i]:.4f}",
                f"{rec['load_normal'][i]:.4f}",
                f"{rec['load_lateral'][i]:.4f}",
                int(rec["capture"][i]),
            ])


def visualize_record(rec, summary, out_dir, fps=10, render_3d=True, make_gifs=True,
                     camera_size=(960, 540), three_d_size=(1500, 650)):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    idxs = sample_indices(rec, fps)
    save_mp4([camera_frame(rec, i, camera_size) for i in idxs], out / "camera.mp4", fps)
    camera_frames_all = [camera_frame(rec, i, camera_size) for i in idxs]
    if len(idxs) > 8:
        pick = [int(round(k * (len(idxs) - 1) / 7)) for k in range(8)]
    else:
        pick = list(range(len(idxs)))
    camera_contact_sheet(
        camera_frames_all, pick, [rec["time"][idxs[i]] for i in pick],
        out / "camera_contact.png",
    )
    if make_gifs:
        save_gif(camera_frames_all, out / "camera.gif", fps, size=(640, 360))
    if render_3d:
        frames3d = render_3d_frames(rec, fps, three_d_size)
        save_mp4(frames3d, out / "trajectory3d.mp4", fps)
        if make_gifs:
            save_gif(frames3d, out / "trajectory3d.gif", fps, size=(720, 540))
        frames3d[-1].save(out / "trajectory3d_final.png")
    plot_speed(rec, out / "speed.png")
    plot_load(rec, out / "load_factor.png")
    if rec["capture"].any():
        cidx = int(np.flatnonzero(rec["capture"])[0])
        cidx = int(round(0.72 * cidx))
    else:
        cidx = len(rec["time"]) - 1
    make_dashboard(
        rec, camera_frame(rec, cidx, camera_size), out / "speed.png",
        out / "load_factor.png", out / "dashboard.png",
    )
    write_telemetry(rec, summary, out / "telemetry.csv")
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    summary = dict(summary)
    summary["artifacts"] = sorted(p.name for p in out.iterdir() if p.is_file())
    with open(out / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return out
