"""Run reference-only navigation, combined camera simulation, or detector replay."""

import argparse
from hashlib import sha256
import math
from pathlib import Path
from statistics import mean, median
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import yaml

from course19_followup_reporting import capture_log
from run_visual_framing import identity as visual_identity, load_config as load_visual, output_lock, save_checkpoint
from pursuit_rl.artifacts.io import file_sha256, read_json, write_json
from pursuit_rl.evaluation.pairing import match_episode_rows
from pursuit_rl.joint_framing.navigation import OBS_DIM, ROUTES, NavigationBatch
from pursuit_rl.joint_framing.optics import FrameScore, MountedCamera, replay_detector
from pursuit_rl.joint_framing.reporting import publish
from pursuit_rl.learning.ppo import AsymmetricPPO
from pursuit_rl.vision.training import collect_dagger, create_policy, fit_dagger, optimize_ppo

DEFAULT = ROOT / "configs/joint_framing.yaml"
FLIGHT_METHODS = ("flight_actor", "waypoint_pd")
CAMERA_METHODS = ("camera_actor", "image_pd")


def configuration(path):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    visual_path = path.parent / config["visual_config"]
    camera, visual = load_visual(visual_path)
    marks = {course["id"]: course for course in visual["courses"] + visual["holdout"]}
    navigation, tr, ev, optics = (config[k] for k in ("navigation", "training", "evaluation", "camera_evaluation"))
    for entry in ("dt", "steps"):
        if navigation[entry] != visual["scene"][entry]:
            raise ValueError("Match the navigation and virtual-camera time grids")
    for value in (navigation["steps"], ev["episodes_per_seed"], tr["envs"], tr["rounds_per_course"],
                  tr["segment_steps"], tr["imitation_batch_size"]):
        if type(value) is not int or value < 1:
            raise ValueError("Step and batch sizes must be positive integers")
    if type(tr["imitation_updates"]) is not int or tr["imitation_updates"] < 0:
        raise ValueError("Imitation updates must be a nonnegative integer")
    for section, keys in ((navigation, ("dt", "velocity_scale", "response_s", "tolerance")),
                          (tr, ("imitation_lr",)), (optics, ("max_loss_s", "replay_max_gap_s"))):
        if not all(0 < section[k] < math.inf for k in keys):
            raise ValueError("Invalid simulation or scoring scale")
    if not 0 <= optics["edge_margin"] < .5 or not 0 <= optics["mount_disturbance_deg"] < 45:
        raise ValueError("Invalid simulated camera settings")
    if not all(0 <= optics[k] <= 1 for k in ("min_inner", "min_visible")):
        raise ValueError("Invalid camera scoring threshold")
    if not all(0 <= tr[k] <= 1 for k in ("gamma", "lam")):
        raise ValueError("Invalid PPO discount")
    teacher = navigation["teacher"]
    if not all(0 <= teacher[k] < math.inf for k in ("kp", "kd")) or not 0 <= teacher["mix"] <= 1:
        raise ValueError("Invalid waypoint baseline settings")
    seeds = ev["validation_seeds"] + ev["holdout_seeds"]
    if (not ev["validation_seeds"] or not ev["holdout_seeds"] or len(seeds) != len(set(seeds))
            or any(type(s) is not int or not 0 <= s < 1_000_000 for s in seeds)):
        raise ValueError("Provide nonempty disjoint scenario seeds below 1,000,000")
    courses = config["courses"]
    ids = [c["id"] for c in courses]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Provide unique course IDs")
    for course in courses:
        if (not course["id"].replace("_", "").isalnum() or course["route"] not in ROUTES
                or course["marker_course"] not in marks or not 0 <= course["span"] < math.inf
                or (course["route"] == "hold" and course["span"] != 0)):
            raise ValueError("Invalid preset route or scenario")
        if not all(0 <= course[k] <= 1 for k in ("min_in_band", "pass_rate")):
            raise ValueError("Invalid course scoring threshold")
    return config, camera, visual, visual_path, marks


def new_state(command, budget, smoke):
    return dict(status="running", current="准备", command=command, budget=budget, done=0, rows=[], smoke=smoke)


def checkpoint_identity(args, visual_path):
    source = [Path(__file__), *(ROOT / "pursuit_rl/joint_framing").glob("*.py"),
              ROOT / "scripts/run_visual_framing.py",
              ROOT / "pursuit_rl/vision/training.py", ROOT / "pursuit_rl/vision/framing.py",
              ROOT / "pursuit_rl/vision/detections.py", ROOT / "pursuit_rl/learning/ppo.py",
              ROOT / "pursuit_rl/learning/buffers.py", ROOT / "pursuit_rl/evaluation/pairing.py",
              ROOT / "pursuit_rl/simulation/torch_device.py"]
    return dict(schema="joint-framing-flight-v1", config=file_sha256(args.config), visual=file_sha256(visual_path),
                code={p.relative_to(ROOT).as_posix(): file_sha256(p) for p in sorted(source)})


def flight_model(visual, device, train=True):
    return AsymmetricPPO(OBS_DIM, OBS_DIM, dict(visual["model"], action_dim=2), device, create_optimizers=train)


def steps(config, smoke):
    return 8 if smoke else config["navigation"]["steps"]


def flight_stats(rows):
    return dict(success_rate=mean(row["success"] for row in rows),
                in_band_fraction=mean(row["in_band_fraction"] for row in rows),
                error_rms=mean(row["error_rms"] for row in rows))


@torch.no_grad()
def assess_flight(args, config, course, model):
    settings = config["evaluation"]
    seeds = settings["validation_seeds"][:1] if args.smoke else settings["validation_seeds"]
    count = 2 if args.smoke else settings["episodes_per_seed"]
    result = {}
    for method in FLIGHT_METHODS:
        rows = []
        for seed in seeds:
            task = NavigationBatch(config["navigation"], course, count, steps(config, args.smoke), seed, args.device)
            for _ in range(task.steps):
                action = (model.predict_tensor(task.observe()) if method == "flight_actor"
                          else task.pd(config["navigation"]["teacher"]))
                task.step(action)
            rows.extend(dict(row, seed=seed, slot=slot) for slot, row in enumerate(task.cases()))
        result[method] = rows
    return result


def train_flight(args, config, visual, signature):
    tr = config["training"].copy()
    if args.smoke:
        tr.update(envs=2, rounds_per_course=1, segment_steps=4, imitation_updates=1, imitation_batch_size=8)
    limit = tr["rounds_per_course"]
    run = dict(signature, seed=args.seed, smoke=args.smoke, device=str(args.device), torch=str(torch.__version__))
    checkpoint = args.out / "flight.pt"
    launch = args.out / "launch.json"
    if launch.exists() and (not args.resume or read_json(launch) != run):
        raise ValueError("Use the original arguments with --resume or choose a new output directory")
    torch.manual_seed(args.seed)
    model = flight_model(visual, args.device)
    state = dict(new_state("flight", len(config["courses"]) * limit, args.smoke), passed=[])
    cursor = (0, 0)
    if args.resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["identity"] != run:
            raise ValueError("Flight checkpoint identity mismatch")
        model.load_state_dict(saved["model"])
        model.actor_optimizer.load_state_dict(saved["actor_optimizer"])
        model.critic_optimizer.load_state_dict(saved["critic_optimizer"])
        state, cursor = saved["progress"], saved["cursor"]
    state["status"] = "running"
    write_json(launch, run)
    save_checkpoint(checkpoint, model, run, state, cursor)
    teacher = config["navigation"]["teacher"]
    end = "冒烟完成" if args.smoke else "课程已通过"
    try:
        for index in range(cursor[0], len(config["courses"])):
            course = config["courses"][index]
            start = cursor[1] if index == cursor[0] else 0
            passed = False
            for round_ in range(start, limit):
                seed = 20_000_000 + args.seed * 1_000_000 + index * limit * 2 + round_ * 2
                torch.manual_seed(seed)
                name = course["id"]
                state["current"] = f"{name} · 第 {round_ + 1}/{limit} 轮"
                publish(args.out, state)
                print(state["current"], flush=True)
                demo = NavigationBatch(config["navigation"], course, tr["envs"], steps(config, args.smoke), seed, args.device)
                observations, targets = collect_dagger(model, demo, teacher)
                imitation = fit_dagger(model, observations, targets, tr)
                episode = NavigationBatch(config["navigation"], course, tr["envs"], demo.steps, seed + 1, args.device)
                ppo = optimize_ppo(model, episode, "symmetric", tr)
                evaluation = assess_flight(args, config, course, model)
                report = {m: flight_stats(rows) for m, rows in evaluation.items()}
                state["rows"] = [row for row in state["rows"] if row["course"] != name]
                state["rows"].extend(dict(data, course=name, method=m) for m, data in report.items())
                state["done"] += 1
                rate = report["flight_actor"]["success_rate"]
                passed = args.smoke or rate >= course["pass_rate"]
                if passed and not args.smoke:
                    state["passed"].append(name)
                cursor = (index + 1, 0) if passed else (index, round_ + 1)
                write_json(args.out / "validation" / name / f"round_{round_ + 1}.json",
                           dict(scores=report, episodes=evaluation, imitation=imitation, ppo=ppo))
                save_checkpoint(checkpoint, model, run, state, cursor)
                publish(args.out, state)
                print(f"{name} · success={rate:.1%} · promote={passed} · smoke={args.smoke}", flush=True)
                if passed:
                    break
            if not passed:
                end = f"{course['id']} 未达到晋级门槛"
                break
    except (Exception, KeyboardInterrupt):
        state["status"] = "interrupted" if isinstance(sys.exc_info()[1], KeyboardInterrupt) else "failed"
        publish(args.out, state)
        raise
    state.update(status="completed", current=end)
    save_checkpoint(checkpoint, model, run, state, cursor)
    publish(args.out, state)


@torch.no_grad()
def joint_episode(args, config, camera, visual, mark, course, flight, optic, flight_method, camera_method, seed):
    count = 2 if args.smoke else config["evaluation"]["episodes_per_seed"]
    horizon = steps(config, args.smoke)
    nav = NavigationBatch(config["navigation"], course, count, horizon, seed, args.device)
    virtual_camera = MountedCamera(camera, visual["scene"], mark, count, seed + 1_000_000,
                                   visual["training"]["history"], args.device, step_limit=horizon)
    scoring = FrameScore(virtual_camera, config["camera_evaluation"])
    track = [nav.position]
    for _ in range(horizon):
        # The route Actor receives only its own state and the predeclared reference.
        translation = (flight.predict_tensor(nav.observe()) if flight_method == "flight_actor"
                       else nav.pd(config["navigation"]["teacher"]))
        nav.step(translation)
        track.append(nav.position)
        pan_tilt = (optic.predict_tensor(virtual_camera.observe()) if camera_method == "camera_actor"
                    else virtual_camera.pd(visual["teacher"]))
        # A synthetic optical mount offset, computed solely from simulated motion.
        factor = math.radians(config["camera_evaluation"]["mount_disturbance_deg"])
        virtual_camera.mount = factor * (nav.velocity / config["navigation"]["velocity_scale"]).clamp(-1, 1)
        virtual_camera.step(pan_tilt)
        scoring.update(virtual_camera)
    route_digest = sha256(torch.stack(track).cpu().contiguous().numpy().tobytes()).hexdigest()
    rows = [dict(seed=seed, slot=slot, flight=a, framing=b, success=a["success"] and b["success"])
            for slot, (a, b) in enumerate(zip(nav.cases(), scoring.cases(virtual_camera)))]
    return rows, route_digest


def assess_joint(args, config, camera, visual, visual_path, marks, signature, progress):
    flight = flight_model(visual, args.device, train=False)
    saved = torch.load(args.flight_checkpoint, map_location="cpu", weights_only=True)
    if any(saved["identity"][key] != value for key, value in signature.items()):
        raise ValueError("Use a flight checkpoint that matches this experiment")
    if saved["identity"]["smoke"] and not args.smoke:
        raise ValueError("Use a full flight checkpoint for formal evaluation")
    flight.load_state_dict(saved["model"])
    saved_camera = torch.load(args.camera_checkpoint, map_location="cpu", weights_only=True)
    optic_mode = saved_camera["identity"]["critic"]
    visual_version = visual_identity(argparse.Namespace(config=visual_path), optic_mode)
    if any(saved_camera["identity"].get(key) != value for key, value in visual_version.items()):
        raise ValueError("Use a camera checkpoint from the matching visual-framing experiment")
    if saved_camera["identity"]["smoke"] and not args.smoke:
        raise ValueError("Use a full framing checkpoint for formal evaluation")
    optic = create_policy(visual, optic_mode, args.device, train=False)
    optic.load_state_dict(saved_camera["model"])
    seeds = config["evaluation"]["holdout_seeds"][:1] if args.smoke else config["evaluation"]["holdout_seeds"]
    overall = {}
    for course in config["courses"]:
        key = course["id"]
        combined = {}
        for fm in FLIGHT_METHODS:
            by_seed = {}
            for cm in CAMERA_METHODS:
                method = f"{fm}+{cm}"
                rows = []
                for seed in seeds:
                    progress["current"] = f"{key} · {method} · 场景种子 {seed}"
                    publish(args.out, progress)
                    cases, digest = joint_episode(args, config, camera, visual, marks[course["marker_course"]],
                                                  course, flight, optic, fm, cm, seed)
                    if by_seed.setdefault(seed, digest) != digest:
                        raise RuntimeError("Camera choice changed the reference-only flight trajectory")
                    rows.extend(cases)
                    progress["done"] += 1
                framing = [row["framing"] for row in rows]
                room = [row["mean_margin"] for row in framing if row["mean_margin"] is not None]
                errors = [row["error_p95_deg"] for row in framing if row["error_p95_deg"] is not None]
                stats = flight_stats([row["flight"] for row in rows])
                stats.update(flight_success_rate=stats["success_rate"], success_rate=mean(row["success"] for row in rows),
                             framing_success_rate=mean(row["success"] for row in framing),
                             visible_fraction=mean(row["visible_fraction"] for row in framing),
                             inner_fraction=mean(row["inner_fraction"] for row in framing),
                             longest_loss_s=mean(row["longest_loss_s"] for row in framing),
                             mean_margin=mean(room) if room else None,
                             median_episode_p95_deg=median(errors) if errors else None, episodes=len(rows))
                combined[method] = dict(summary=stats, episodes=rows, trajectory_sha256=dict(by_seed))
                progress["rows"].append(dict(stats, course=key, method=method))
                print(f"{key} · {method} · success={stats['success_rate']:.1%}", flush=True)
        baseline = combined["waypoint_pd+image_pd"]["episodes"]
        for cell in combined.values():
            pairs = match_episode_rows(baseline, cell["episodes"])
            cell["paired_vs_pd"] = dict(gained=sum(not a["success"] and b["success"] for a, b in pairs),
                                        lost=sum(a["success"] and not b["success"] for a, b in pairs))
        write_json(args.out / "paired" / f"{key}.json", combined)
        overall[key] = {name: {k: v for k, v in cell.items() if k != "episodes"}
                        for name, cell in combined.items()}
    write_json(args.out / "comparison.json", {"experiment": signature, "smoke": args.smoke, "seeds": seeds,
                 "courses": overall,
                 "flight_checkpoint": file_sha256(args.flight_checkpoint),
                 "camera_checkpoint": file_sha256(args.camera_checkpoint),
                 "passed_flight_courses": saved["progress"]["passed"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("flight", "evaluate", "replay"))
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--flight-checkpoint", type=Path)
    parser.add_argument("--camera-checkpoint", type=Path)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.seed < 100_000:
        parser.error("Use a seed between 0 and 99,999")
    if args.mode == "evaluate" and not (args.flight_checkpoint and args.camera_checkpoint):
        parser.error("evaluate requires --flight-checkpoint and --camera-checkpoint")
    if args.mode == "replay" and not args.input:
        parser.error("replay requires detector JSONL via --input")
    if args.resume and args.mode != "flight":
        parser.error("--resume is for the flight curriculum")
    args.device = torch.device(args.device)
    if args.device.type not in ("cpu", "cuda") or (args.device.type == "cuda" and not torch.cuda.is_available()):
        parser.error("Select CPU or a visible CUDA GPU")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    with output_lock(args.out), capture_log(args.out):
        state = None
        try:
            config, camera, visual, visual_path, marks = configuration(args.config)
            signature = checkpoint_identity(args, visual_path)
            if args.mode == "flight":
                if (args.out / "progress.json").exists() and read_json(args.out / "progress.json").get("command") != "flight":
                    raise ValueError("Use a different output directory for flight training")
                train_flight(args, config, visual, signature)
                return 0
            if (args.out / "progress.json").exists() or (args.out / "flight.pt").exists():
                raise ValueError("Use a fresh output directory for joint evaluation or replay")
            budget = (len(config["courses"]) * len(FLIGHT_METHODS) * len(CAMERA_METHODS)
                      * (1 if args.smoke else len(config["evaluation"]["holdout_seeds"]))) if args.mode == "evaluate" else 1
            state = new_state(args.mode, budget, args.smoke)
            if args.mode == "evaluate":
                assess_joint(args, config, camera, visual, visual_path, marks, signature, state)
            else:
                criteria = config["camera_evaluation"]
                state["current"] = "离线读取检测记录"
                publish(args.out, state)
                with args.input.open(encoding="utf-8") as stream:
                    result = replay_detector(stream, camera, criteria["edge_margin"], criteria["replay_max_gap_s"])
                write_json(args.out / "replay.json", result)
                state["rows"].append(dict(result, course="实拍记录", method="detector"))
                state["rows"][-1].pop("rows")
                state["done"] = 1
            state.update(status="completed", current="报告已生成")
            publish(args.out, state)
        except (Exception, KeyboardInterrupt) as error:
            if state is not None:
                state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                             current=str(error))
                publish(args.out, state)
            if isinstance(error, KeyboardInterrupt):
                return 130
            traceback.print_exc()
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
