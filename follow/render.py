"""Reproducible plots and synchronized offline videos. No torch required for rendering."""

import argparse, subprocess, shutil
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from matplotlib import font_manager
from .tasks import spans, HZ

NAVY = "#0a1828"
TEAL = "#32dfbd"
AMBER = "#ffb652"
WHITE = "#eff7ff"
GRAY = "#9bb5c9"
BLUE = "#78b7ff"


def plots(x, folder, task, gap=2, tol=0.3, resolution=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = (np.arange(len(x)) + 1) / HZ
    pos = x[:, 5:8]
    ref = x[:, 8:11]
    goal = ref + [gap, 0, 0]

    def finish(fig, name):
        fig.savefig(folder / (name + ".png"), dpi=140, bbox_inches="tight")
        plt.close(fig)

    for dim in [2, 3]:
        fig = plt.figure(figsize=(9, 5))
        ax = fig.add_subplot(111, projection="3d" if dim == 3 else None)
        for points, label, color, style in [
            (goal, "Subject", "#ce7017", "-"),
            (ref, "Desired camera", "#6279b4", "--"),
            (pos, "Camera", "#008777", "-"),
        ]:
            ax.plot(*points[:, :dim].T, label=label, color=color, ls=style)
            ax.scatter(*points[-1, :dim], color=color, s=18)
        ax.set(
            xlabel="North (m)", ylabel="East (m)", title=f"{task}   /   {t[-1]:.2f} s"
        )
        if dim == 3:
            ax.set_zlabel("Down (m)")
            ax.invert_zaxis()
        else:
            ax.axis("equal")
        ax.legend()
        finish(fig, "trajectory_3d" if dim == 3 else "trajectory_xy")

    def curve(name, title, y, labels, limit=None):
        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.plot(t, y, lw=1.2)
        ax.legend(labels, ncol=len(labels), loc="upper right")
        if limit is not None:
            ax.axhline(limit, color="#d45044", ls="--")
        ax.set(
            xlabel="Time (s)", title=task + "   /   " + title, xlim=(0, max(0.1, t[-1]))
        )
        ax.grid(alpha=0.2)
        finish(fig, name)

    curve(
        "tracking_error",
        "Position error (cm)",
        100 * np.column_stack((pos - ref, x[:, 0])),
        ["N", "E", "D", "Norm"],
        100 * tol,
    )
    curve("distance", "Subject range (m)", x[:, 2], ["Range"], gap)
    curve(
        "attitude",
        "Body attitude (deg)",
        np.rad2deg(x[:, 19:22]),
        ["Roll", "Pitch", "Yaw"],
    )
    curve(
        "actions", "Normalized command", x[:, 22:], ["Thrust", "Roll", "Pitch", "Yaw"]
    )
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
    axes[0].plot(t, x[:, 15:17])
    axes[0].legend(["cx", "cy"])
    axes[0].set_title(task + "   /   Normalized camera box")
    axes[1].plot(t, x[:, 17:19], alpha=0.8)
    axes[1].plot(t, x[:, 13], ls="--", color="black")
    axes[1].legend(["Width", "Height", "True side"])
    axes[1].set_xlabel("Time (s)")
    finish(fig, "bbox_history")
    if resolution is not None:
        curve(
            "box_pixels",
            "Width (px)",
            x[:, [13, 17]] * resolution[0],
            ["True", "Measured"],
        )
        curve("relative", "Local camera error (m)", pos - ref, ["N", "E", "D"])


@lru_cache(None)
def font(size):
    return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)


def label(d, xy, s, size=16, color=WHITE):
    d.text(xy, s, font=font(size), fill=color)


def canvas(x, task, smoke, slot, gap, tol, warm):
    im = Image.new("RGB", (1280, 720), NAVY)
    d = ImageDraw.Draw(im)
    label(d, (24, 15), task + "   /   SIMULATED FILMING", 23)
    label(d, (453, 20), f"SLOT {slot:02}     •     50 Hz", 15, GRAY)
    d.rectangle((0, 64, 799, 543), fill="#102339")
    label(d, (22, 76), "WORLD    /    oblique projection", 15, GRAY)
    # Oblique projection of NED tracks, orthographic with one common scale.
    pos = x[:, 5:8]
    ref = x[:, 8:11]
    goal = ref + [gap, 0, 0]
    M = np.array([[0.9, -0.24], [0.42, 0.5], [0, 0.9]])
    cloud = np.vstack((pos, goal, ref)) @ M
    scale = min(695, *(np.array([680, 286]) / np.maximum(np.ptp(cloud, axis=0), 0.5)))
    bias = [400, 300] - (cloud.min(0) + cloud.max(0)) * scale / 2

    def project(v):
        return np.asarray(v) @ M * scale + bias

    wp = [project(a) for a in (pos, ref, goal)]
    grid_layer = Image.new("RGB", (800, 350), "#102339")
    g = ImageDraw.Draw(grid_layer)
    step = max(1, int(40 / scale))
    anchor = ref[len(x) // 2]
    for a in range(-25, 26):
        for endpoints in [((a, -30, 0), (a, 30, 0)), ((-30, a, 0), (30, a, 0))]:
            g.line(
                [
                    tuple(project(anchor + np.asarray(v) * step) - [0, 121])
                    for v in endpoints
                ],
                fill="#1a3149",
            )
    im.paste(grid_layer, (0, 121))
    label(d, (580, 76), f"GRID   {step} m    /    NED", 14, GRAY)
    for path in wp[1:]:
        for point in path[::35]:
            u, v = point
            d.ellipse((u - 1, v - 1, u + 1, v + 1), fill="#50677f")
    for j, (name, color) in enumerate(
        zip(["CAMERA", "REFERENCE", "SUBJECT"], [TEAL, BLUE, AMBER])
    ):
        label(d, (24 + j * 157, 508), name, 15, color)
    # Static chart grid only; the trace advances with playback.
    label(d, (22, 557), "POSITION ERROR   /   cm", 15, GRAY)
    maxcm = max(50, 120 * tol, float(x[:, 0].max() * 105))

    def y(v):
        return 682 - 90 * v / maxcm

    d.line((22, y(100 * tol), 994, y(100 * tol)), fill="#a56256", width=2)
    label(d, (999, y(100 * tol) - 9), f"{100*tol:g}", 13, AMBER)
    d.line((22, 683, 994, 683), fill=GRAY)
    phases = (
        list(spans(task, smoke))
        if warm is None
        else [(0, warm, "settling"), (warm, len(x), "scoring")]
    )
    for a, b, k in phases:
        if a >= len(x):
            continue
        xx = 22 + 972 * a / len(x)
        d.line((xx, 592, xx, 682), fill="#314961")
        label(d, (xx, 686), f"{a/HZ:g}s", 13, GRAY)
    grid = np.column_stack((np.linspace(22, 994, len(x)), y(x[:, 0] * 100))).astype(int)
    return im, wp, grid, phases


def draw_camera(d, row):
    # Square stabilized pinhole camera, horizon at cy=.5 and normalized focal length .5.
    d.rectangle((800, 64, 1279, 543), fill="#95c4dc")
    d.rectangle((800, 304, 1279, 543), fill="#4a665e")
    altitude = max(0.2, -float(row[7]))
    for dist in range(10, 201, 5):
        z = dist - row[5]
        if z > altitude:
            py = 304 + 240 * altitude / z
            d.line((800, py, 1279, py), fill="#658178")
    for stripe in range(-15, 16):
        px = 1040 + 240 * (stripe * 2 - row[6]) / altitude
        d.line((1040, 304, max(800, min(1279, px)), 543), fill="#58776f")
    for z in [160, 320]:
        d.line((800 + z, 64, 800 + z, 543), fill="#bed5d6")
        d.line((800, 64 + z, 1279, 64 + z), fill="#bed5d6")
    cx, cy, w, h = row[11:15]
    u, v = 800 + 480 * cx, 64 + 480 * cy

    def rect(w, h):
        return (u - 240 * w, v - 240 * h, u + 240 * w, v + 240 * h)

    d.rectangle(rect(w, h), fill="#e66b34", outline="#fff5df", width=2)
    d.rectangle(rect(w * 0.48, h * 0.48), fill="#ffcf82")
    u, v = 800 + 480 * row[15], 64 + 480 * row[16]
    d.rectangle(rect(*row[17:19]), outline="#003550", width=2)
    d.line((1032, 304, 1048, 304), fill=WHITE)
    d.line((1040, 296, 1040, 312), fill=WHITE)
    d.rectangle((809, 73, 1055, 101), fill=NAVY)
    label(d, (817, 78), "SYNTHETIC   /   camera + box", 14)


def video(x, folder, task, slot, smoke, fps, views, gap=2, tol=0.3, warm=None):
    if not shutil.which("ffmpeg"):
        raise RuntimeError("Install ffmpeg with libx264")
    base, wp, grid, phases = canvas(x, task, smoke, slot, gap, tol, warm)
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x720",
        "-r",
        str(fps),
        "-i",
        "-",
    ]
    files = []
    for name, crop in [
        ("dashboard", None),
        ("camera_view", "480:480:800:64"),
        ("world_view", "800:480:0:64"),
    ]:
        if name != "dashboard" and not views:
            continue
        dest = folder / f"{name}.mp4"
        files.append(dest)
        command += ["-map", "0:v"]
        if crop:
            command += ["-vf", "crop=" + crop]
        command += [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-threads",
            "2",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dest.with_suffix(".tmp.mp4")),
        ]
    proc = subprocess.Popen(command, stdin=subprocess.PIPE)
    prev = 0
    try:
        for frame in range((len(x) * fps + HZ - 1) // HZ):
            i = min(len(x) - 1, (frame + 1) * HZ // fps - 1)
            row = x[i]
            d = ImageDraw.Draw(base)
            if i > prev:
                for path, col in zip(wp, [TEAL, BLUE, AMBER]):
                    d.line(list(map(tuple, path[prev : i + 1])), fill=col, width=2)
                d.line(list(map(tuple, grid[prev : i + 1])), fill=TEAL, width=2)
            prev = i
            im = base.copy()
            d = ImageDraw.Draw(im)
            for path, col in zip(wp, [TEAL, BLUE, AMBER]):
                xx, yy = path[i]
                d.ellipse((xx - 6, yy - 6, xx + 6, yy + 6), fill=col, outline=WHITE)
            d.line([tuple(wp[0][i]), tuple(wp[2][i])], fill=GRAY)
            u, v = wp[0][i]
            d.line((u - 8, v - 8, u + 8, v + 8), fill=TEAL, width=2)
            d.line((u - 8, v + 8, u + 8, v - 8), fill=TEAL, width=2)
            for dx in (-8, 8):
                for dy in (-8, 8):
                    d.ellipse(
                        (u + dx - 3, v + dy - 2, u + dx + 3, v + dy + 2),
                        outline=TEAL,
                        width=2,
                    )
            draw_camera(d, row)
            phase = next(k for a, b, k in phases if a <= i < b)
            if task == "T08":
                variant = ("SMALL", "JITTER", "LARGE", "COMBINED", "DRIFT", "CLEAN")[
                    min(5, (i + 1) // (12 if smoke else 750))
                ]
                label(d, (818, 20), phase.upper() + " / " + variant, 15, TEAL)
            else:
                label(d, (818, 17), phase.upper(), 20, TEAL)
            label(d, (1060, 16), f"{(i+1)/HZ:6.2f} / {len(x)/HZ:.1f} s", 18)
            label(d, (1050, 560), f"Error   {row[0]*100:5.1f} cm", 19)
            label(d, (1050, 602), f"Range   {row[2]:.2f} m", 19)
            status = (
                "EXIT"
                if row[4]
                else ("IN BAND" if row[0] < tol and row[1] < 0.1 else "OUT OF BAND")
            )
            label(d, (1050, 650), status, 18, TEAL if status == "IN BAND" else AMBER)
            if frame == 0 or frame == len(x) * fps // HZ // 2:
                im.save(folder / "preview.png")
            proc.stdin.write(im.tobytes())
    finally:
        proc.stdin.close()
        status = proc.wait()
    if status:
        raise RuntimeError("ffmpeg failed")
    for f in files:
        f.with_suffix(".tmp.mp4").replace(f)


def retention(path):
    import csv
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return
    levels = sorted({r["course"] for r in rows})
    tests = sorted({r["test"] for r in rows})
    values = np.full((len(levels), len(tests)), np.nan)
    labels = {}
    for r in rows:
        values[levels.index(r["course"]), tests.index(r["test"])] = float(r["success"])
        labels[r["course"]] = r["step"]
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    im = ax.imshow(values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(tests)), tests)
    ax.set_yticks(range(len(levels)), [k + " / " + labels[k] for k in levels])
    ax.set(
        xlabel="Validation course",
        ylabel="Training course / update",
        title="Retention | latest validation per course",
    )
    for (i, j), value in np.ndenumerate(values):
        if np.isfinite(value):
            ax.text(
                j,
                i,
                f"{value:.0%}",
                ha="center",
                va="center",
                color="white" if value > 0.55 else NAVY,
            )
    fig.colorbar(im, ax=ax)
    fig.savefig(path.with_suffix(".png"), dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--trace", choices=["median", "first", "worst"], default="median")
    p.add_argument("--video", choices=["none", "dashboard", "all"], default="all")
    p.add_argument("--fps", type=int, choices=[5, 10, 25, 50], default=25)
    p.add_argument("--all-runs", action="store_true")
    p.add_argument("--tasks", nargs="+")
    from .config import options

    a = options(
        p,
        dict(
            trace=lambda v: v in ("first", "median", "worst"),
            video=lambda v: v in ("dashboard", "none", "all"),
            fps=lambda v: type(v) == int and v in (5, 10, 25, 50),
            all_runs=lambda v: type(v) == bool,
        ),
    )
    matrices = list(a.root.rglob("retention.csv"))
    for file in matrices:
        retention(file)
    paths = sorted(a.root.rglob(a.trace + ".npz"))
    seen = set()
    for path in paths:
        with np.load(path) as data:
            task = str(data["task"])
            if (task in seen and not a.all_runs) or (a.tasks and task not in a.tasks):
                continue
            seen.add(task)
            x = data["x"]
            folder = path.parent / a.trace
            folder.mkdir(exist_ok=True)
            print("Rendering", folder, flush=True)
            gap = float(data.get("gap", 2))
            tol = float(data.get("tol", 0.3))
            warm = int(data["warm"]) if "warm" in data else None
            plots(x, folder, task, gap, tol, data.get("resolution"))
            if a.video != "none":
                video(
                    x,
                    folder,
                    task,
                    int(data["slot"]),
                    bool(data["smoke"]),
                    a.fps,
                    a.video == "all",
                    gap,
                    tol,
                    warm,
                )
    if not seen and not matrices:
        p.error("No matching traces")


if __name__ == "__main__":
    main()
