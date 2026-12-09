"""Train simulated preset navigation and evaluate its independent virtual camera."""

import argparse
from hashlib import sha256
import math
from pathlib import Path
from statistics import mean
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
from pursuit_rl.joint_framing.optics import FrameScore, MountedCamera
from pursuit_rl.reference_envelope.navigation import ReferenceBatch, limits
from pursuit_rl.reference_envelope.reporting import publish
from pursuit_rl.reference_envelope.training import create_route_policy, demonstrate, ppo_update
from pursuit_rl.vision.training import create_policy, fit_dagger

DEFAULT = ROOT / "configs/reference_envelope.yaml"
NAVIGATION = ("route_actor", "reference_pd")
CAMERAS = ("camera_actor", "image_pd")


def configuration(path):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    visual_path = path.parent / data["visual_config"]
    camera, visual = load_visual(visual_path)
    scene, train, ev, optics = (data[key] for key in ("scene", "training", "evaluation", "optics"))
    lo, hi = limits(scene)
    if any(not math.isfinite(a) or not math.isfinite(b) or b <= a for a, b in zip(lo, hi)):
        raise ValueError("Invalid 3-D envelope")
    for key in ("step_s", "horizontal_speed_mps", "vertical_speed_mps", "response_s",
                "horizontal_tolerance_m", "vertical_tolerance_m"):
        if not 0 < scene[key] < math.inf:
            raise ValueError(f"Invalid scene scale {key}")
    ratio = scene["step_s"] / visual["scene"]["dt"]
    if ratio < 1 or not math.isclose(ratio, round(ratio)):
        raise ValueError("The navigation step must be a multiple of the camera step")
    if any(type(v) is not int or v < 1 for v in (*[train[k] for k in
           ("envs", "rounds_per_course", "segment_steps", "imitation_batch_size")], ev["episodes_per_seed"])):
        raise ValueError("Training and evaluation counts must be positive integers")
    if (type(train["imitation_updates"]) is not int or train["imitation_updates"] < 0
            or not 0 < train["imitation_lr"] < math.inf or any(not 0 <= train[k] <= 1 for k in ("gamma", "lam"))):
        raise ValueError("Invalid training rates")
    teacher = scene["teacher"]
    if any(not 0 <= teacher[k] < math.inf for k in ("kp", "kd")) or not 0 <= teacher["mix"] <= 1:
        raise ValueError("Invalid reference PD parameters")
    if (not 0 <= optics["edge_margin"] < .5 or not 0 <= optics["max_loss_s"] < math.inf
            or not 0 <= optics["mount_disturbance_deg"] < 45
            or any(not 0 <= optics[k] <= 1 for k in ("min_visible", "min_inner"))):
        raise ValueError("Invalid camera scoring or mount disturbance")
    validation, holdout = ev["validation_seeds"], ev["holdout_seeds"]
    if (not validation or not holdout or len(set(validation + holdout)) != len(validation + holdout)
            or any(type(x) is not int or not 0 <= x < 1_000_000 for x in validation + holdout)):
        raise ValueError("Use distinct validation and holdout seeds below 1,000,000")
    markers = {row["id"]: row for row in visual["courses"] + visual["holdout"]}
    if not data["courses"] or not data["holdout"]:
        raise ValueError("Provide both training courses and independent holdouts")
    ids = set()
    for row in data["courses"] + data["holdout"]:
        name, waypoints = row["id"], row["waypoints_m"]
        if name in ids or not name.replace("_", "").isalnum() or row["marker_course"] not in markers:
            raise ValueError("Invalid course ID or unknown marker")
        ids.add(name)
        interval = row["duration_s"] / scene["step_s"]
        if not math.isfinite(interval) or not 2 <= interval or not math.isclose(interval, round(interval)):
            raise ValueError(f"{name}: duration does not match the step grid")
        if len(waypoints) < 2 or any(len(p) != 3 or any(not a <= v <= b for v, a, b in zip(p, lo, hi))
                                     for p in waypoints):
            raise ValueError(f"{name}: every reference waypoint must lie inside the envelope")
        jitter = scene["spawn_jitter_m"]
        if len(jitter) != 3 or any(not (0 <= j and a <= v - j and v + j <= b)
                                   for j, v, a, b in zip(jitter, waypoints[0], lo, hi)):
            raise ValueError(f"{name}: some possible spawn points lie outside the envelope")
        if not 0 <= row["min_in_band"] <= 1 or not 0 <= row.get("pass_rate", 1) <= 1:
            raise ValueError("Invalid course scoring")
    if any("pass_rate" not in row for row in data["courses"]):
        raise ValueError("Every training course needs a promotion threshold")
    return data, visual, visual_path, camera, markers


def signature(args, visual_path):
    files = [Path(__file__), *(ROOT / "pursuit_rl/reference_envelope").glob("*.py"),
             ROOT / "pursuit_rl/vision/training.py", ROOT / "pursuit_rl/learning/ppo.py",
             ROOT / "pursuit_rl/learning/buffers.py", ROOT / "pursuit_rl/joint_framing/optics.py",
             ROOT / "pursuit_rl/simulation/torch_device.py"]
    return dict(schema="reference-envelope-v1", config=file_sha256(args.config), visual=file_sha256(visual_path),
                code={p.relative_to(ROOT).as_posix(): file_sha256(p) for p in sorted(files)})


def initial(args, budget):
    return dict(status="running", current="准备", budget=budget, done=0, rows=[], smoke=args.smoke)


def route_summary(rows):
    return dict(success_rate=mean(row["success"] for row in rows),
                out_of_bounds=sum(row["out_of_bounds"] for row in rows),
                **{key: mean(row[key] for row in rows) for key in (
                    "horizontal_rms_m", "altitude_rms_m", "terminal_error_m", "in_band_fraction")},
                peak_error_m=max(row["peak_error_m"] for row in rows),
                realized_peak_speed_mps=max(row["peak_speed_mps"] for row in rows))


@torch.no_grad()
def run_case(args, cfg, course, seed, navigation, method, optics=None):
    count = 2 if args.smoke else cfg["evaluation"]["episodes_per_seed"]
    route = ReferenceBatch(cfg["scene"], course, count, seed, args.device, args.smoke)
    track = [route.position]
    if optics is not None:
        camera, visual, marker, model, method_camera = optics
        ratio = round(route.dt / visual["scene"]["dt"])
        scene = dict(visual["scene"], steps=route.steps * ratio)
        gimbal = MountedCamera(camera, scene, marker, count, seed + 1_000_000, visual["training"]["history"], args.device)
        scores = FrameScore(gimbal, cfg["optics"])
        motion_scale = math.radians(cfg["optics"]["mount_disturbance_deg"])
    for _ in range(route.steps):
        action = navigation.predict_tensor(route.observations()) if method == "route_actor" else route.pd()
        route.step(action)
        track.append(route.position)
        if optics is not None:
            # A virtual mount disturbance depends only on simulated route motion.
            gimbal.mount = motion_scale * (route.velocity[:, :2] / route.scale[0]).clamp(-1, 1)
            for _ in range(ratio):
                tilt = (model.predict_tensor(gimbal.observe()) if method_camera == "camera_actor"
                        else gimbal.pd(visual["teacher"]))
                gimbal.step(tilt)
                scores.update(gimbal)
    camera_rows = scores.cases(gimbal) if optics is not None else [None] * count
    rows = []
    for slot, (nav, frame) in enumerate(zip(route.cases(), camera_rows)):
        scored = dict(seed=seed, slot=slot, navigation=nav, success=bool(nav["success"]))
        if frame is not None:
            scored.update(framing=frame, success=bool(nav["success"] and frame["success"]))
        rows.append(scored)
    digest = sha256(torch.stack(track).cpu().contiguous().numpy().tobytes()).hexdigest()
    return rows, digest


def training(args, cfg, visual, identity):
    setup = cfg["training"].copy()
    if args.smoke:
        setup.update(envs=2, rounds_per_course=1, segment_steps=4, imitation_updates=1, imitation_batch_size=8)
    rounds = setup["rounds_per_course"]
    path = args.out / "route.pt"
    launch = args.out / "launch.json"
    run = dict(identity, device=str(args.device), seed=args.seed, smoke=args.smoke, torch=str(torch.__version__))
    if launch.exists() and (not args.resume or read_json(launch) != run):
        raise ValueError("Resume with original arguments or use a new directory")
    if not args.resume and path.exists():
        raise ValueError("The output directory already contains a route checkpoint")
    torch.manual_seed(args.seed)
    model = create_route_policy(visual["model"], args.device)
    state = dict(initial(args, len(cfg["courses"]) * rounds), passed=[], mode="train")
    cursor = (0, 0)
    if args.resume:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["identity"] != run:
            raise ValueError("Use the matching route checkpoint")
        for part in ("actor_optimizer", "critic_optimizer"):
            getattr(model, part).load_state_dict(saved[part])
        model.load_state_dict(saved["model"])
        cursor, state = saved["cursor"], saved["progress"]
    state["status"] = "running"
    write_json(launch, run)
    save_checkpoint(path, model, run, state, cursor)
    end = "冒烟完成" if args.smoke else "课程已通过"
    try:
        for index in range(cursor[0], len(cfg["courses"])):
            course = cfg["courses"][index]
            start = cursor[1] if index == cursor[0] else 0
            promoted = False
            for step in range(start, rounds):
                seed = 35_000_000 + args.seed * 1_000_000 + (index * rounds + step) * 2
                torch.manual_seed(seed)
                name = course["id"]
                state["current"] = f"{name} · 第 {step + 1}/{rounds} 轮"
                publish(args.out, state)
                demo = ReferenceBatch(cfg["scene"], course, setup["envs"], seed, args.device, args.smoke)
                values, labels = demonstrate(model, demo, cfg["scene"]["teacher"]["mix"])
                imitation = fit_dagger(model, values, labels, setup)
                task = ReferenceBatch(cfg["scene"], course, setup["envs"], seed + 1, args.device, args.smoke)
                optimization = ppo_update(model, task, setup)
                scenes = cfg["evaluation"]["validation_seeds"]
                scenes = scenes[:1] if args.smoke else scenes
                outputs = {}
                for method in NAVIGATION:
                    samples = [ep["navigation"] for s in scenes for ep in run_case(args, cfg, course, s, model, method)[0]]
                    outputs[method] = route_summary(samples)
                rate = outputs["route_actor"]["success_rate"]
                promoted = args.smoke or rate >= course["pass_rate"]
                if promoted and not args.smoke:
                    state["passed"].append(name)
                state["done"] += 1
                state["rows"] = [r for r in state["rows"] if r["course"] != name]
                state["rows"].extend(dict(row, course=name, method=m) for m, row in outputs.items())
                cursor = (index + 1, 0) if promoted else (index, step + 1)
                write_json(args.out / "validation" / name / f"round_{step + 1}.json",
                           dict(methods=outputs, imitation=imitation, ppo=optimization))
                save_checkpoint(path, model, run, state, cursor)
                publish(args.out, state)
                print(f"{state['current']} · success={rate:.1%} · smoke={args.smoke}", flush=True)
                if promoted:
                    break
            if not promoted:
                end = f"{course['id']} 未达晋级门槛"
                break
    except (Exception, KeyboardInterrupt):
        state["status"] = "interrupted" if isinstance(sys.exc_info()[1], KeyboardInterrupt) else "failed"
        publish(args.out, state)
        raise
    state.update(status="completed", current=end)
    save_checkpoint(path, model, run, state, cursor)
    publish(args.out, state)


def evaluation(args, cfg, visual, visual_path, camera, markers, identity, state):
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if any(saved["identity"].get(k) != v for k, v in identity.items()) or (saved["identity"]["smoke"] and not args.smoke):
        raise ValueError("Use a matching route checkpoint")
    model = create_route_policy(visual["model"], args.device, train=False)
    model.load_state_dict(saved["model"])
    camera_model = None
    if args.camera_checkpoint:
        optic = torch.load(args.camera_checkpoint, map_location="cpu", weights_only=True)
        mode = optic["identity"]["critic"]
        expected = visual_identity(argparse.Namespace(config=visual_path), mode)
        if any(optic["identity"].get(k) != v for k, v in expected.items()) or (optic["identity"]["smoke"] and not args.smoke):
            raise ValueError("Use a matching visual-framing checkpoint")
        camera_model = create_policy(visual, mode, args.device, train=False)
        camera_model.load_state_dict(optic["model"])
    camera_methods = CAMERAS if camera_model is not None else (None,)
    seeds = cfg["evaluation"]["holdout_seeds"]
    seeds = seeds[:1] if args.smoke else seeds
    report = {}
    for course in cfg["courses"] + cfg["holdout"]:
        name = course["id"]
        methods = {}
        for nav_method in NAVIGATION:
            fingerprints = {}
            for visual_method in camera_methods:
                key = f"{nav_method}+{visual_method}" if visual_method else nav_method
                optical = (camera, visual, markers[course["marker_course"]], camera_model, visual_method) if visual_method else None
                gathered = []
                for seed in seeds:
                    state["current"] = f"{name} · {key} · 场景种子 {seed}"
                    publish(args.out, state)
                    records, digest = run_case(args, cfg, course, seed, model, nav_method, optical)
                    if fingerprints.setdefault(seed, digest) != digest:
                        raise RuntimeError("Camera method altered the predeclared route trajectory")
                    gathered.extend(records)
                    state["done"] += 1
                stats = route_summary([r["navigation"] for r in gathered])
                if optical:
                    framing = [r["framing"] for r in gathered]
                    stats.update(flight_success_rate=stats["success_rate"],
                                 success_rate=mean(row["success"] for row in gathered),
                                 framing_success_rate=mean(row["success"] for row in framing),
                                 **{field: mean(row[field] for row in framing)
                                    for field in ("visible_fraction", "inner_fraction", "longest_loss_s")})
                stats["episodes"] = len(gathered)
                methods[key] = dict(summary=stats, episodes=gathered, trajectory_sha256=dict(fingerprints))
                state["rows"].append(dict(stats, method=key, course=name))
        baseline = "reference_pd+image_pd" if camera_model is not None else "reference_pd"
        for value in methods.values():
            pairs = match_episode_rows(methods[baseline]["episodes"], value["episodes"])
            value["paired_vs_pd"] = dict(gained=sum(not a["success"] and b["success"] for a, b in pairs),
                                         lost=sum(a["success"] and not b["success"] for a, b in pairs))
        write_json(args.out / "paired" / f"{name}.json", methods)
        report[name] = {m: {k: v for k, v in data.items() if k != "episodes"} for m, data in methods.items()}
        print(f"{name} · {len(methods)} 个组合已评估", flush=True)
    write_json(args.out / "comparison.json", dict(identity=identity, smoke=args.smoke, seeds=seeds,
               route_checkpoint_sha256=file_sha256(args.checkpoint),
               camera_checkpoint_sha256=file_sha256(args.camera_checkpoint) if args.camera_checkpoint else None,
               passed=saved["progress"]["passed"], courses=report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "evaluate"))
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--camera-checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.mode == "evaluate" and (args.checkpoint is None or args.resume):
        parser.error("Evaluate requires --checkpoint and a new output directory")
    if not 0 <= args.seed < 100_000:
        parser.error("Choose a seed between 0 and 99,999")
    args.device = torch.device(args.device)
    if args.device.type not in ("cpu", "cuda") or (args.device.type == "cuda" and not torch.cuda.is_available()):
        parser.error("Select CPU or an available CUDA device")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    with output_lock(args.out), capture_log(args.out):
        state = None
        try:
            cfg, visual, visual_path, camera, markers = configuration(args.config)
            identity = signature(args, visual_path)
            if args.mode == "train":
                if (args.out / "progress.json").exists() and read_json(args.out / "progress.json").get("mode") != "train":
                    raise ValueError("Choose a new directory for training")
                training(args, cfg, visual, identity)
                return 0
            if (args.out / "progress.json").exists() or (args.out / "route.pt").exists():
                raise ValueError("Choose a new directory for frozen evaluation")
            count = len(cfg["courses"]) + len(cfg["holdout"])
            seeds = 1 if args.smoke else len(cfg["evaluation"]["holdout_seeds"])
            state = dict(initial(args, count * seeds * (4 if args.camera_checkpoint else 2)), mode="evaluate")
            evaluation(args, cfg, visual, visual_path, camera, markers, identity, state)
            state.update(status="completed", current="报告已生成")
            publish(args.out, state)
        except (Exception, KeyboardInterrupt) as error:
            if state is not None:
                state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", current=str(error))
                publish(args.out, state)
            if isinstance(error, KeyboardInterrupt):
                return 130
            traceback.print_exc()
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
