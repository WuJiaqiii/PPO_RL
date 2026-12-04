"""Paired pure-PN / PD / frozen-student first-entry tests on six fixed waypoints."""

import argparse
import copy
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import torch
import yaml

from run_cooperative_v2 import REPO, prepare_runner

sys.path.insert(0, str(REPO))
from pursuit_rl.guidance import PurePNVelocityGuidance, pn_velocity_command


EXPERIMENT = REPO / "configs/cooperative_ablations/18_fixed_waypoint_pn.json"
SCHEMA = "cooperative-fixed-waypoint-pn-results-v1"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def merge(base, overlay):
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        result[key] = (
            merge(result[key], value)
            if isinstance(value, dict) and isinstance(result.get(key), dict)
            else copy.deepcopy(value)
        )
    return result


def load_experiment(path, seen=()):
    path = path.resolve()
    if path in seen:
        raise ValueError("Experiment inheritance contains a cycle")
    value = json.loads(path.read_text())
    parent = value.pop("extends", None)
    base, files, curriculum = {}, {}, None
    if parent:
        base, files, curriculum = load_experiment(path.parent / parent, (*seen, path))
    if "curriculum" in value:
        curriculum = (path.parent / value["curriculum"]).resolve()
    files[path.name] = digest(path)
    return merge(base, value), files, curriculum


def observed_own_state(env):
    """Only the delayed onboard sample, never the actual plant state."""
    indices = (env.clock - env.delays) % len(env.readings)
    return env.readings[indices, env.slots].split(3, dim=1)


def initial_heading(env):
    direction = env.vehicle.rot[:, :, 0].clone()
    direction[:, 2] = 0.0
    return torch.nn.functional.normalize(direction, dim=1)


def apply_launch(env, goal, launch, seed):
    if launch["heading"] == "native":
        return
    if launch["heading"] != "goal_aligned":
        raise ValueError("Unknown launch heading")
    generator = torch.Generator().manual_seed(seed + 991733)
    sign = torch.where(torch.rand(env.n, generator=generator) < 0.5, -1.0, 1.0)
    r = goal - env.vehicle.pos
    desired = torch.atan2(r[:, 1], r[:, 0]) + sign * math.radians(launch["offset_deg"])
    current = torch.atan2(env.vehicle.rot[:, 1, 0], env.vehicle.rot[:, 0, 0])
    angle = desired - current
    rotation = torch.eye(3).repeat(env.n, 1, 1)
    rotation[:, 0, 0] = rotation[:, 1, 1] = angle.cos()
    rotation[:, 1, 0], rotation[:, 0, 1] = angle.sin(), -angle.sin()
    env.vehicle.rot = rotation.bmm(env.vehicle.rot)


def initial_state_digest(env):
    state = sha256()
    tensors = {f"vehicle.{k}": v for k, v in vars(env.vehicle).items() if torch.is_tensor(v)}
    tensors.update(reference=env.pos, wind=env.wind, delays=env.delays)
    for name, tensor in sorted(tensors.items()):
        state.update(name.encode())
        state.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        state.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return state.hexdigest()


def make_command(env, course, actor, method, experiment, goal, cruise, launch_direction, pn_guidance=None):
    if method == "student":
        return course.policy_action(actor, env)
    if method == "route_pd":
        return env.teacher(compensate=False)
    position, velocity = observed_own_state(env)
    relative = goal - position
    gain = env.profile["velocity_gain"]
    if method == "goal_pd":
        settings = experiment["goal_pd"]
        desired = settings["kp"] * relative - settings["kd"] * velocity
        command = velocity + desired / gain
    else:
        pn = experiment["pn"]
        if method in pn["navigation_constants"]:
            if pn_guidance is None:
                raise ValueError("Turn-rate PPN requires one persistent guidance state per rollout")
            command, _ = pn_guidance.command(relative, torch.zeros_like(velocity), velocity, env.dt)
        else:
            command, _ = pn_velocity_command(
                relative, torch.zeros_like(velocity), velocity, launch_direction, cruise,
                navigation_constant=pn["acceleration_methods"][method],
                velocity_gain=gain, minimum_range_m=pn["minimum_range_m"],
                low_speed_mps=pn["acceleration_low_speed_mps"], speed_hold=pn["acceleration_speed_hold"],
            )
    return (command / env.scale).clamp(-0.99, 0.99)


@torch.inference_mode()
def rollout(course, actor, index, seed, count, method, experiment, trace_slots, trace_step_s):
    started = perf_counter()
    env = course.environment(index, count, seed, holdout=True)
    if env.task != "fixed_rendezvous":
        raise ValueError("This benchmark only accepts known static-waypoint tasks")
    # Native curriculum: the waypoint and planned cruise setting are public at reset.
    # The fixed route is generated from that known waypoint; no dynamic-target
    # future trajectory, real wind, drag, or mass is available to the controllers.
    goal = env.pos[-1].clone()
    cruise = env.vel.norm(dim=-1).amax(dim=0)
    apply_launch(env, goal, experiment["launch"], seed)
    heading = initial_heading(env)
    pn = experiment["pn"]
    pn_guidance = (PurePNVelocityGuidance(heading, cruise, pn["navigation_constants"][method], pn["minimum_range_m"])
                   if method in pn["navigation_constants"] else None)
    initial_hash = initial_state_digest(env)
    initial_range = (goal - env.vehicle.pos).norm(dim=1)
    bearing = torch.nn.functional.normalize(goal - env.vehicle.pos, dim=1)
    initial_angle = torch.rad2deg((heading * bearing).sum(1).clamp(-1, 1).acos())
    minimum_range = initial_range.clone()
    max_speed = env.vehicle.vel.norm(dim=1)
    max_tilt = torch.zeros(count)
    command_saturation = torch.zeros(count)
    ticks = torch.zeros(count)
    acceleration_cost = torch.zeros(count)
    previous_velocity = env.vehicle.vel.clone()
    trace, stride = [], max(1, round(trace_step_s / env.dt))
    limits = {
        "tilt_limit_deg": env.profile["tilt_limit_deg"],
        "feedback_acceleration_limit_mps2": env.profile["acceleration_limit"],
        "velocity_gain": env.profile["velocity_gain"],
        "velocity_scale_mps": env.scale.tolist(),
        "policy_step_s": env.dt,
        "physics_step_s": env.physics_step,
        "success_radius_m": env.settings["success_radius_m"],
    }
    for _ in range(env.steps):
        live = env.active.clone()
        action = make_command(env, course, actor, method, experiment, goal, cruise, heading, pn_guidance)
        if not torch.isfinite(action).all():
            raise RuntimeError("A controller produced a non-finite command")
        ticks += live
        command_saturation += live & (action.abs().amax(dim=1) >= 0.989)
        env.step(action)
        distance = (goal - env.vehicle.pos).norm(dim=1)
        minimum_range = torch.minimum(minimum_range, distance.masked_fill(~live, float("inf")))
        speed = env.vehicle.vel.norm(dim=1)
        max_speed = torch.maximum(max_speed, speed.masked_fill(~live, 0))
        tilt = torch.rad2deg(env.vehicle.rot[:, 2, 2].clamp(-1.0, 1.0).acos())
        max_tilt = torch.maximum(max_tilt, tilt.masked_fill(~live, 0))
        acceleration = (env.vehicle.vel - previous_velocity) / env.dt
        acceleration_cost += acceleration.square().sum(1).masked_fill(~live, 0) * env.dt
        previous_velocity = env.vehicle.vel.clone()
        if trace_slots and (env.clock % stride == 0 or not env.active.any()):
            trace.append({
                "time_s": env.clock * env.dt,
                "slots": {str(i): {
                    "active_before_step": bool(live[i]),
                    "position_m": env.vehicle.pos[i].tolist(),
                    "velocity_mps": env.vehicle.vel[i].tolist(),
                    "goal_m": goal[i].tolist(),
                    "distance_m": float(distance[i]),
                    "command_mps": (action[i] * env.scale).tolist(),
                } for i in trace_slots},
            })
        if not env.active.any():
            break
    rows = []
    for i, row in enumerate(env.cases()):
        rows.append({
            **row, "seed": seed, "slot": i,
            "initial_range_m": float(initial_range[i]),
            "initial_heading_error_deg": float(initial_angle[i]),
            "announced_cruise_speed_mps": float(cruise[i]),
            "minimum_goal_distance_m": float(minimum_range[i]),
            "max_policy_tick_speed_mps": float(max_speed[i]),
            "max_policy_tick_tilt_deg": float(max_tilt[i]),
            "command_saturation_fraction": float(command_saturation[i] / ticks[i].clamp_min(1)),
            "integral_squared_policy_tick_acceleration_m2_s3": float(acceleration_cost[i]),
        })
    return {
        "initial_state_sha256": initial_hash, "limits": limits,
        "horizon_s": env.steps * env.dt, "episodes": rows,
        "trace": trace, "wall_seconds": perf_counter() - started,
    }


def wilson(successes, episodes):
    z = 1.959963984540054
    p, d = successes / episodes, 1 + z*z / episodes
    center = (p + z*z / (2*episodes)) / d
    half = z * math.sqrt(p*(1-p)/episodes + z*z/(4*episodes**2)) / d
    return [max(0.0, center-half), min(1.0, center+half)]


def metrics(rows, horizon):
    successes = sum(r["success"] for r in rows)
    result = {
        "episodes": len(rows), "successes": successes,
        "success_rate": successes / len(rows),
        "success_rate_wilson95": wilson(successes, len(rows)),
        "boundary_exits": sum(r["boundary_exit"] for r in rows),
        "spacing_safety_stops": sum(r["spacing_safety_stop"] for r in rows),
        "mean_arrival_with_timeouts_s": sum(
            r["arrival_time_s"] if r["success"] else horizon for r in rows
        ) / len(rows),
    }
    for key in ["arrival_time_s", "terminal_speed_mps"]:
        values = [r[key] for r in rows if r["success"] and r.get(key) is not None]
        result["median_successful_" + key] = median(values) if values else None
    for key in ["minimum_goal_distance_m", "command_saturation_fraction", "integral_squared_policy_tick_acceleration_m2_s3", "max_policy_tick_speed_mps"]:
        result["median_" + key] = median(r[key] for r in rows)
    return result


def paired(rows, baseline):
    a = {(r["seed"], r["slot"]): r for r in rows}
    b = {(r["seed"], r["slot"]): r for r in baseline}
    if len(a) != len(rows) or len(b) != len(baseline) or a.keys() != b.keys():
        raise ValueError("Paired comparison requires identical unique (seed, slot) keys")
    common = [k for k in a if a[k]["success"] and b[k]["success"]]
    return {
        "episodes": len(a), "both_successes": len(common),
        "method_only_successes": sum(a[k]["success"] and not b[k]["success"] for k in a),
        "baseline_only_successes": sum(b[k]["success"] and not a[k]["success"] for k in a),
        "median_method_minus_baseline_arrival_s_among_both_successes": (
            median(a[k]["arrival_time_s"] - b[k]["arrival_time_s"] for k in common) if common else None
        ),
    }


def validate_round(data, identity, level, seed, count, methods):
    if data.get("identity") != identity or data.get("level") != level or data.get("seed") != seed:
        raise ValueError("Existing round belongs to different inputs; choose a different output directory")
    if set(data.get("methods", {})) != set(methods):
        raise ValueError("Round has missing or unexpected methods")
    hashes = set()
    for method in methods:
        record = data["methods"][method]
        rows = record["episodes"]
        if [(r["seed"], r["slot"]) for r in rows] != [(seed, i) for i in range(count)]:
            raise ValueError("Round has missing or misordered episodes")
        hashes.add(record["initial_state_sha256"])
        for row in rows:
            if row["success"] and (row["boundary_exit"] or row["spacing_safety_stop"] or row["arrival_time_s"] is None):
                raise ValueError("Invalid successful episode")
    if len(hashes) != 1:
        raise ValueError("Methods were evaluated from different initial conditions")
    if len({json.dumps(data['methods'][m]['limits'], sort_keys=True) for m in methods}) != 1:
        raise ValueError("Methods do not share actuator limits and scoring")


def summarize(args, identity, levels, seeds, count, methods):
    output = {}
    for level in levels:
        rounds = []
        for seed in seeds:
            path = args.out / "rounds" / level["id"] / f"{seed}.json"
            if not path.exists():
                raise ValueError(f"Incomplete experiment: missing {path}")
            data = json.loads(path.read_text())
            validate_round(data, identity, level, seed, count, methods)
            rounds.append(data)
        rows = {m: [r for record in rounds for r in record["methods"][m]["episodes"]] for m in methods}
        horizon = rounds[0]["methods"][methods[0]]["horizon_s"]
        output[level["id"]] = {
            "number": level["number"], "horizon_s": horizon,
            "methods": {m: {"metrics": metrics(rows[m], horizon), "paired": {
                baseline: paired(rows[m], rows[baseline]) for baseline in ["student", "goal_pd", "route_pd"]
                if baseline in rows and baseline != m
            }} for m in methods},
        }
    totals = {m: {"episodes": sum(v["methods"][m]["metrics"]["episodes"] for v in output.values()),
                  "successes": sum(v["methods"][m]["metrics"]["successes"] for v in output.values())}
              for m in methods}
    result = {
        "schema": SCHEMA, "identity": identity, "levels": output, "totals": totals,
        "scope": "Known stationary waypoint, native first-entry radius/deadline; no dynamic-target or all-course certification.",
        "interpretation": [
            "ppn_3/4/5 integrate the pure PN turn-rate command into a constant-speed velocity reference; no CVC, position/altitude PD, target acceleration compensation or terminal switch.",
            "ppn_acceleration_3 is a separate interface diagnostic: physical PPN lateral acceleration plus own-speed hold, mapped through the same velocity gain.",
            "route_pd and student retain the existing public waypoint-to-time-reference planner; goal_pd and PPN use the static goal directly.",
            "The student retains its trained 28D representation. Equal plant limits and underlying measurements do not make all architectures identical.",
            "Arrival-time medians condition on success. Use success rate, timeout-inclusive time, terminal speed and paired losses together.",
            "Wilson intervals describe episode variability conditional on this frozen student, not uncertainty across training seeds.",
            "All predeclared N values remain in the report. Choose N only on development, never by the holdout winner.",
        ],
    }
    write_json(args.out / f"summary_{args.split}.json", result)
    print(json.dumps(totals), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["run", "summarize"])
    cli.add_argument("--source", type=Path, required=True, help="Frozen last_accepted.pt; never updated")
    cli.add_argument("--experiment", type=Path, default=EXPERIMENT)
    cli.add_argument("--config", type=Path, help="Optional matching 52/59-course YAML")
    cli.add_argument("--split", choices=["pilot", "development", "holdout"], default="pilot")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--shard", default="1/1", help="Partition (level, seed) jobs; methods stay paired")
    cli.add_argument("--level", action="append")
    cli.add_argument("--method", action="append")
    cli.add_argument("--trace-slot", type=int, action="append", default=[])
    cli.add_argument("--trace-every-s", type=float, default=0.2)
    args = cli.parse_args()
    torch.set_num_threads(1)
    experiment, files, curriculum_path = load_experiment(args.experiment)
    if args.config:
        curriculum_path = args.config.resolve()
    curriculum = yaml.safe_load(curriculum_path.read_text())
    if experiment.get("schema") != "cooperative-fixed-waypoint-pn-comparison-v1":
        cli.error("Unsupported experiment schema")
    methods = args.method or experiment["methods"]
    if len(methods) != len(set(methods)) or set(methods) - set(experiment["methods"]):
        cli.error("Methods must be unique declared methods")
    split = experiment["splits"][args.split]
    seeds, count = split["seeds"], split["episodes_per_seed"]
    if count < 1 or len(seeds) != len(set(seeds)) or any(not isinstance(s, int) or s < 0 for s in seeds):
        cli.error("Invalid episode count or scenario seeds")
    development = set(experiment["splits"]["development"]["seeds"])
    holdout = set(experiment["splits"]["holdout"]["seeds"])
    old_seeds = set(curriculum["training"]["training_seeds"])
    for fold in curriculum["evaluation"].values():
        if isinstance(fold, dict):
            old_seeds.update(fold.get("seeds", []))
    if development & holdout or (development | holdout) & old_seeds:
        cli.error("Development and holdout must be disjoint and use fresh scenario seeds")
    if set(seeds) & old_seeds:
        cli.error("This split reuses native course training/evaluation seeds")
    if any(s < 0 or s >= count for s in args.trace_slot) or not math.isfinite(args.trace_every_s) or args.trace_every_s <= 0:
        cli.error("Trace slots/interval are outside this split")
    pn = experiment["pn"]
    if pn["variant"] != "pure_pn_normal_to_own_velocity" or pn["cruise_speed_source"] != "announced_static_route_cruise":
        cli.error("Unsupported PPN variant or cruise source")
    if pn["velocity_interface"] != "constant_speed_reference_direction_integrates_N_times_LOS_angular_rate":
        cli.error("Unsupported PPN velocity interface")
    if not 0 < pn["minimum_range_m"] < curriculum["task_defaults"]["fixed_rendezvous"]["success_radius_m"]:
        cli.error("PN distance regularization must lie inside the capture radius")
    if not isinstance(pn["acceleration_speed_hold"], bool) or not math.isfinite(pn["acceleration_low_speed_mps"]) or pn["acceleration_low_speed_mps"] <= 0:
        cli.error("Invalid PN speed-hold settings")
    if any(not math.isfinite(n) or n <= 0 for n in [*pn["navigation_constants"].values(), *pn["acceleration_methods"].values()]):
        cli.error("PN navigation constants must be finite and positive")
    if set(methods) - {"student", "route_pd", "goal_pd", *pn["navigation_constants"], *pn["acceleration_methods"]}:
        cli.error("Unsupported controller method")
    launch = experiment["launch"]
    if launch["heading"] not in ("native", "goal_aligned") or not math.isfinite(launch["offset_deg"]) or not 0 <= launch["offset_deg"] <= 180:
        cli.error("Invalid launch heading or offset")
    if launch["heading"] == "native" and launch["offset_deg"] != 0:
        cli.error("Native launch must not silently ignore a heading offset")
    raw = args.source.read_bytes()
    source = torch.load(BytesIO(raw), map_location="cpu", weights_only=True)
    if source.get("schema") != "cooperative-flight-course-checkpoint-v1" or source.get("config_sha256") != digest(curriculum_path):
        cli.error("Frozen checkpoint and curriculum hash do not match")
    if not args.config and digest(curriculum_path) != experiment["curriculum_sha256"]:
        cli.error("Default curriculum differs from the registered experiment")
    if source.get("observation_dim") != 28 or not source.get("action_context"):
        cli.error("This runner requires the current 28D action-context checkpoint")
    levels = [{"number": i+1, "id": l["id"], "task": l.get("task", s["task"])}
              for i, (s, l) in enumerate((s, l) for s in curriculum["stages"] for l in s["levels"])
              if l["id"] in (args.level or experiment["levels"])]
    if not levels or set(args.level or experiment["levels"]) != {l["id"] for l in levels} or set(l["id"] for l in levels) - set(experiment["levels"]) or any(l["task"] != "fixed_rendezvous" for l in levels):
        cli.error("All requested levels must be declared fixed-waypoint courses")
    identity = {
        "schema": SCHEMA, "checkpoint_sha256": sha256(raw).hexdigest(),
        "accepted_level_count": source["accepted_level_count"], "training_seed": source["training_seed"],
        "curriculum_sha256": digest(curriculum_path), "experiment_files_sha256": files,
        "resolved_experiment": experiment, "split": args.split, "seeds": seeds, "episodes_per_seed": count,
        "methods": methods, "levels": levels, "torch_version": str(torch.__version__),
        "runner_sha256": digest(Path(__file__)),
        "guidance_sha256": digest(REPO / "pursuit_rl/guidance/proportional_navigation.py"),
        "source_archive_sha256": digest(REPO / "docs/cooperative-flight/source_snapshot.zip"),
        "source_patch_sha256": digest(REPO / "scripts/cooperative_v2_runner.patch"),
        "runner_wrapper_sha256": digest(REPO / "scripts/run_cooperative_v2.py"),
        "engine_package_sha256": {str(p.relative_to(REPO)): digest(p)
                                  for p in sorted((REPO / "pursuit_rl").rglob("*"))
                                  if p.is_file() and p.suffix in (".py", ".yaml")},
        "sensor_semantics": "native delayed own-state sample; known static goal at reset; no oracle disturbances",
        "trace_slots": args.trace_slot, "trace_every_s": args.trace_every_s,
    }
    if args.action == "summarize":
        summarize(args, identity, levels, seeds, count, methods)
        return
    try:
        shard, total = map(int, args.shard.split("/"))
        if not 1 <= shard <= total:
            raise ValueError
    except ValueError:
        cli.error("--shard must be k/n with 1 <= k <= n")
    jobs = [(level, seed) for seed in seeds for level in levels]
    with TemporaryDirectory(prefix="cooperative-pn-") as temporary:
        sys.path.insert(0, str(prepare_runner(Path(temporary)).parent))
        import cooperative_curriculum as api
        course = api.Curriculum(SimpleNamespace(repo=REPO, config=curriculum_path, action_context=True, fit_device="cpu"), evaluation_checkpoint=source)
        tilt = curriculum["simulation"]["controller_tilt_limit_deg"]
        if not 0 < tilt <= course.cfg["physics"]["max_tilt_deg"]:
            cli.error("Curriculum tilt exceeds the plant envelope")
        course.profile = dict(course.profile, tilt_limit_deg=float(tilt))
        actor = course.new_policy(source["training_seed"], action_context=True)
        actor.load_state_dict(source["model"])
        actor.actor.eval()
        for level, seed in jobs[shard-1::total]:
            path = args.out / "rounds" / level["id"] / f"{seed}.json"
            if path.exists():
                validate_round(json.loads(path.read_text()), identity, level, seed, count, methods)
                print("REUSED", level["id"], seed, flush=True)
                continue
            records = {}
            for method in methods:
                records[method] = rollout(course, actor, level["number"]-1, seed, count, method, experiment, args.trace_slot, args.trace_every_s)
                print("EVALUATED", level["id"], seed, method,
                      sum(r["success"] for r in records[method]["episodes"]), "/", count,
                      "seconds", round(records[method]["wall_seconds"], 2), flush=True)
            data = {"identity": identity, "level": level, "seed": seed, "methods": records}
            validate_round(data, identity, level, seed, count, methods)
            write_json(path, data)
    if total == 1:
        summarize(args, identity, levels, seeds, count, methods)


if __name__ == "__main__":
    main()
