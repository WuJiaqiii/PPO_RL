"""Replay evaluated course levels and render successful simulation telemetry."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from run_cooperative_v2_tilt40 import PATCH, REPO, prepare_runner

from pursuit_rl.artifacts.io import file_sha256 as digest
from pursuit_rl.artifacts.io import read_json
from pursuit_rl.artifacts.io import write_legacy_json as write_json


DEFAULT_CONFIG = (
    REPO / "configs/cooperative_flight_curriculum_v2_3km_30mps_tilt40_randomized59.yaml"
)
COLUMNS = (
    "time_s",
    "aircraft_north_m",
    "aircraft_east_m",
    "aircraft_up_m",
    "reference_north_m",
    "reference_east_m",
    "reference_up_m",
    "aircraft_horizontal_speed_mps",
    "reference_horizontal_speed_mps",
    "aircraft_speed_3d_mps",
    "load_factor_g",
    "position_error_m",
)


@torch.inference_mode()
def replay(course, actor, level, count, seed):
    env = course.environment(level, count, seed, holdout=True)
    positions = [env.vehicle.pos.clone()]
    velocities = [env.vehicle.vel.clone()]
    stopping_ticks = torch.full((count,), env.steps)
    for _ in range(env.steps):
        active = env.active.clone()
        env.step(course.policy_action(actor, env))
        stopping_ticks[active & ~env.active] = env.clock
        positions.append(env.vehicle.pos.clone())
        velocities.append(env.vehicle.vel.clone())
        if not env.active.any():
            break
    return (
        env,
        env.cases(),
        torch.stack(positions),
        torch.stack(velocities),
        stopping_ticks,
    )


def telemetry(positions, velocities, reference, reference_velocity, dt, g):
    gravity = velocities.new_tensor([0, 0, g])
    load = velocities.new_full((len(velocities),), float("nan"))
    load[1:] = ((velocities.diff(dim=0) / dt - gravity).norm(dim=1)) / g
    # Keep NED for dynamics and export height above the simulation origin.
    ned_to_neu = positions.new_tensor([1, 1, -1])
    return torch.column_stack(
        (
            torch.arange(len(positions), dtype=positions.dtype) * dt,
            positions * ned_to_neu,
            reference * ned_to_neu,
            velocities[:, :2].norm(dim=1),
            reference_velocity[:, :2].norm(dim=1),
            velocities.norm(dim=1),
            load,
            (positions - reference).norm(dim=1),
        )
    ).numpy()


def draw_signals(plt, data, title, path):
    time, speed, reference, load = data[:, 0], data[:, 7], data[:, 8], data[:, 10]
    fig, (ax_speed, ax_load) = plt.subplots(2, 1, sharex=True, figsize=(9, 5.3))
    ax_speed.plot(
        time, reference, "--", label="Reference", color="#6a7689", linewidth=1.2
    )
    ax_speed.plot(time, speed, label="Aircraft", color="#156b78", linewidth=1.5)
    ax_speed.legend(loc="best", frameon=False)
    ax_speed.set_ylabel("Horizontal speed (m/s)")
    ax_load.plot(time, load, color="#a45431", linewidth=1.25)
    ax_load.axhline(1.0, color="#7d8b9c", linewidth=0.8, linestyle="--")
    ax_load.set_ylabel("Load factor (g)")
    ax_load.set_xlabel("Simulation time (s)")
    for axis in (ax_speed, ax_load):
        axis.grid(axis="y", color="#e2e8ee")
        axis.set_axisbelow(True)
        axis.spines[["right", "top"]].set_visible(False)
    ax_speed.set_title(title, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw_replay(plt, animation, data, title, path, frames, waypoint):
    # Draw local axes so small vertical and lateral changes remain visible.
    origin = data[0, 4:7]
    actor, reference = data[:, 1:4] - origin, data[:, 4:7] - origin
    fig = plt.figure(figsize=(6.8, 5), dpi=100)
    axis = fig.add_subplot(projection="3d", proj_type="ortho")
    axis.plot(*reference.T, "--", color="#6a7689", linewidth=1.5, label="Own reference")
    if waypoint is not None:
        axis.scatter(
            *(waypoint - origin), marker="*", s=65, color="#a45431", label="Waypoint"
        )
    (trail,) = axis.plot([], [], [], color="#156b78", linewidth=2.0, label="Aircraft")
    (point,) = axis.plot([], [], [], "o", color="#156b78", markersize=5)
    (marker,) = axis.plot([], [], [], "o", color="#6a7689", markersize=4)
    clock = axis.text2D(0.02, 0.96, "", transform=axis.transAxes, color="#263347")
    packed = np.concatenate((actor, reference))
    for i, dim in enumerate(
        ("Local north (m)", "Local east (m)", "Relative height (m)")
    ):
        finite = packed[:, i]
        low, high = float(finite.min()), float(finite.max())
        pad = max(0.08 * (high - low), 0.4)
        getattr(axis, ("set_xlim", "set_ylim", "set_zlim")[i])(low - pad, high + pad)
        getattr(axis, ("set_xlabel", "set_ylabel", "set_zlabel")[i])(dim)
    axis.set_title(title, loc="left", fontsize=10)
    axis.view_init(elev=24, azim=-57)
    axis.legend(loc="upper right", frameon=False, fontsize=8)
    samples = np.unique(
        np.linspace(0, len(data) - 1, min(frames, len(data)), dtype=int)
    )

    def update(index):
        trail.set_data_3d(*actor[: index + 1].T)
        point.set_data_3d(*actor[index : index + 1].T)
        marker.set_data_3d(*reference[index : index + 1].T)
        clock.set_text(f"t = {data[index,0]:.1f} s     v = {data[index,7]:.1f} m/s")

    replay = animation.FuncAnimation(
        fig, update, frames=samples, cache_frame_data=False
    )
    replay.save(path, writer=animation.PillowWriter(fps=12))
    plt.close(fig)


def level_report(
    course,
    actor,
    number,
    level,
    folder,
    identity,
    plt,
    animation,
):
    examples = []
    stats = {
        "episodes": 0,
        "successes": 0,
        "boundary_exits": 0,
        "spacing_safety_stops": 0,
    }
    evaluated_seeds = []
    for seed in identity["seeds"]:
        env, rows, positions, velocities, ends = replay(
            course, actor, number - 1, identity["episodes_per_seed"], seed
        )
        evaluated_seeds.append(seed)
        stats["episodes"] += len(rows)
        stats["successes"] += sum(row["success"] for row in rows)
        stats["boundary_exits"] += sum(row["boundary_exit"] for row in rows)
        stats["spacing_safety_stops"] += sum(row["spacing_safety_stop"] for row in rows)
        slots = [i for i, row in enumerate(rows) if row["success"]]
        for slot in slots[: identity["examples_per_level"] - len(examples)]:
            stop = min(int(ends[slot]), len(positions) - 1) + 1
            data = telemetry(
                positions[:stop, slot],
                velocities[:stop, slot],
                env.pos[:stop, slot],
                env.vel[:stop, slot],
                env.dt,
                env.plant.cfg["physics"]["gravity"],
            )
            tag = f"seed_{seed}_slot_{slot:02d}"
            csv_name, curves, gif = (
                f"telemetry_{tag}.csv",
                f"signals_{tag}.png",
                f"replay_{tag}.gif",
            )
            title = f"Level {number:02d} · {level['id']} · {seed}/{slot}"
            np.savetxt(
                folder / csv_name,
                data,
                delimiter=",",
                header=",".join(COLUMNS),
                comments="",
                fmt="%.8g",
            )
            draw_signals(plt, data, title, folder / curves)
            if identity["gif_frames"]:
                waypoint = (
                    env.pos[-1, slot].numpy() * [1, 1, -1]
                    if env.task == "fixed_rendezvous"
                    else None
                )
                draw_replay(
                    plt,
                    animation,
                    data,
                    title,
                    folder / gif,
                    identity["gif_frames"],
                    waypoint,
                )
            examples.append(
                {
                    "seed": seed,
                    "slot": slot,
                    "native_score": rows[slot],
                    "csv": csv_name,
                    "signals_png": curves,
                    "replay_gif": gif if identity["gif_frames"] else None,
                }
            )
        if len(examples) == identity["examples_per_level"]:
            break
    return {
        "identity": identity,
        "level": number,
        "id": level["id"],
        "evaluated_seeds": evaluated_seeds,
        "stats_from_evaluated_batches": stats,
        "successful_examples": examples,
    }


def folder_for(output, number, level):
    return output / "levels" / f"{number:02d}_{level['id']}"


def read_report(folder, identity):
    row = read_json(folder / "report.json")
    if row["identity"] != identity:
        raise ValueError(
            f"Different simulation inputs for {folder}; use a separate --out"
        )
    files = [
        path
        for example in row["successful_examples"]
        for name in ("csv", "signals_png", "replay_gif")
        if (path := example[name]) is not None
    ]
    if any(not (folder / path).is_file() for path in files):
        raise ValueError(f"A previously rendered file is missing in {folder}")
    return row


def summarize(output, levels, identity, plt):
    reports = []
    for number, level in levels:
        folder = folder_for(output, number, level)
        row = read_report(folder, identity)
        reports.append((folder, row))
    offset, midpoint, numbers = 0.0, [], []
    fig, (speed_axis, load_axis) = plt.subplots(2, 1, figsize=(12, 5.5), sharex=True)
    for folder, row in reports:
        if not row["successful_examples"]:
            continue
        first = row["successful_examples"][0]
        values = np.loadtxt(folder / first["csv"], delimiter=",", skiprows=1, ndmin=2)
        time = values[:, 0] + offset
        speed_axis.plot(time, values[:, 7], color="#156b78", linewidth=1)
        load_axis.plot(time, values[:, 10], color="#a45431", linewidth=1)
        for axis in (speed_axis, load_axis):
            axis.axvline(offset, linewidth=0.5, color="#d1d9e2")
            axis.spines[["right", "top"]].set_visible(False)
        midpoint.append((time[0] + time[-1]) / 2)
        numbers.append(row["level"])
        offset = float(time[-1])
    series = "course_sequence.png" if numbers else None
    if series:
        entries = np.unique(
            np.linspace(0, len(numbers) - 1, min(12, len(numbers)), dtype=int)
        )
        speed_axis.set_title(
            "First successful replay per level · separate episodes", loc="left"
        )
        speed_axis.set_ylabel("Horizontal speed (m/s)")
        load_axis.set_ylabel("Load factor (g)")
        load_axis.axhline(1, color="#7d8b9c", linestyle="--", linewidth=0.75)
        load_axis.set_xticks(
            [midpoint[i] for i in entries], [str(numbers[i]) for i in entries]
        )
        load_axis.set_xlabel("Cumulative replay time · labels show course level")
        fig.tight_layout()
        fig.savefig(output / series, dpi=160)
    plt.close(fig)
    write_json(
        output / "summary.json",
        {
            "identity": identity,
            "levels": [
                {"directory": str(folder.relative_to(output)), **row}
                for folder, row in reports
            ],
            "overview_png": series,
            "load_factor_definition": "Norm of the policy-step mean acceleration minus NED gravity, divided by g",
            "scope": "The overview concatenates separate successful episodes and the pilot sample stops once enough examples are found.",
        },
    )
    print(f"Rendered summary for {len(reports)} levels", flush=True)


def load_inputs(args, cli):
    if args.run_dir and not args.config:
        args.config = args.run_dir.parent / "curriculum.yaml"
    args.config = args.config or DEFAULT_CONFIG
    config_bytes = args.config.read_bytes()
    plan = yaml.safe_load(config_bytes)
    levels = list(
        enumerate([level for stage in plan["stages"] for level in stage["levels"]], 1)
    )
    requested = set(args.level or [])
    saved = None
    checkpoint = args.checkpoint
    if args.controller == "student":
        if checkpoint is None and args.run_dir:
            certified = args.run_dir / "certified_policy.pt"
            checkpoint = (
                certified if certified.is_file() else args.run_dir / "last_accepted.pt"
            )
        if checkpoint is None:
            cli.error("Student replay requires --run-dir or --checkpoint")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved.get(
            "schema"
        ) != "cooperative-flight-course-checkpoint-v1" or saved.get(
            "config_sha256"
        ) != digest(
            args.config
        ):
            cli.error(
                "Checkpoint and curriculum do not match; use the run's curriculum.yaml"
            )
        accepted = saved["accepted_level_count"]
        if not 0 <= accepted <= len(levels):
            cli.error("Checkpoint contains an invalid accepted level count")
        levels = levels[:accepted]
    elif checkpoint is not None:
        cli.error("Use --reference for the PD simulator profile")
    if requested - {level["id"] for _, level in levels}:
        cli.error(
            "Unknown level or level outside the checkpoint's accepted course prefix"
        )
    if requested:
        levels = [
            (number, level) for number, level in levels if level["id"] in requested
        ]
    if not levels:
        cli.error("No accepted course levels available")
    holdout = plan["evaluation"]["independent_holdout"]
    seeds = args.seeds or holdout["seeds"]
    count = (
        args.episodes_per_seed
        if args.episodes_per_seed is not None
        else holdout["episodes_per_seed_per_level"]
    )
    if count < 1 or any(seed < 0 for seed in seeds) or len(seeds) != len(set(seeds)):
        cli.error("Use a positive episode count and distinct nonnegative seeds")
    reference = args.reference or REPO / plan["initial_policy"]["path"]
    identity = {
        "controller": args.controller,
        "curriculum_sha256": digest(args.config),
        "runner_sha256": digest(Path(__file__)),
        "tilt_patch_sha256": digest(PATCH),
        "base_patch_sha256": digest(REPO / "scripts/cooperative_v2_runner.patch"),
        "simulator_archive_sha256": digest(
            REPO / "docs/cooperative-flight/source_snapshot.zip"
        ),
        "policy_sha256": digest(checkpoint if saved is not None else reference),
        "torch_version": str(torch.__version__),
        "seeds": seeds,
        "episodes_per_seed": count,
        "examples_per_level": args.examples_per_level,
        "gif_frames": args.gif_frames,
    }
    return levels, saved, identity


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("run", "summarize"))
    cli.add_argument("--controller", choices=("student", "pd"), default="student")
    cli.add_argument("--run-dir", type=Path)
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--config", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--level", action="append")
    cli.add_argument("--seeds", nargs="+", type=int)
    cli.add_argument("--episodes-per-seed", type=int)
    cli.add_argument("--examples-per-level", type=int, default=2)
    cli.add_argument(
        "--gif-frames",
        type=int,
        default=72,
        help="Maximum frames per GIF, or zero for CSV and plots only",
    )
    cli.add_argument("--shard", default="1/1")
    args = cli.parse_args()
    if args.examples_per_level < 1 or args.gif_frames == 1 or args.gif_frames < 0:
        cli.error(
            "Use at least one example and either zero or at least two animation frames"
        )
    try:
        shard, nshards = map(int, args.shard.split("/"))
        if not 1 <= shard <= nshards:
            raise ValueError
    except ValueError:
        cli.error("Shard must be k/n with 1 <= k <= n")
    torch.set_num_threads(1)
    levels, saved, identity = load_inputs(args, cli)
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import animation, pyplot as plt

    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "summarize":
        summarize(args.out, levels, identity, plt)
        return

    sys.path.insert(0, str(REPO))
    with TemporaryDirectory(prefix="course-trajectory-replay-") as directory:
        runner = prepare_runner(Path(directory))
        subprocess.run(["git", "apply", str(PATCH)], cwd=directory, check=True)
        sys.path.insert(0, str(runner.parent))
        import cooperative_curriculum as api

        options = SimpleNamespace(
            repo=REPO, config=args.config, reference=args.reference, fit_device="cpu"
        )
        course = api.Curriculum(options, evaluation_checkpoint=saved)
        actor = None
        if saved is not None:
            actor = course.new_policy(saved["training_seed"])
            actor.load_state_dict(saved["model"])
            actor.eval()
        for number, level in levels[shard - 1 :: nshards]:
            destination = folder_for(args.out, number, level)
            if destination.exists():
                read_report(destination, identity)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".render-", dir=destination.parent) as stage:
                staging = Path(stage) / "level"
                staging.mkdir()
                row = level_report(
                    course, actor, number, level, staging, identity, plt, animation
                )
                write_json(staging / "report.json", row)
                staging.rename(destination)
            print(
                f"Level {number:02d} {level['id']}: {len(row['successful_examples'])} successful replays",
                flush=True,
            )
    if nshards == 1:
        summarize(args.out, levels, identity, plt)


if __name__ == "__main__":
    main()
