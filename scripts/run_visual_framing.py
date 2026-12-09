"""Train or evaluate a fixed virtual camera, or inspect offline detector samples."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import math
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import yaml

from course19_followup_reporting import capture_log
from pursuit_rl.artifacts.io import file_sha256, read_json, write_json
from pursuit_rl.training.task_conditioned import cpu_state
from pursuit_rl.vision.detections import CameraIntrinsics, read_detection_features
from pursuit_rl.vision.framing import MOTIONS
from pursuit_rl.vision.reporting import publish
from pursuit_rl.vision.training import collect_dagger, create_policy, evaluate, fit_dagger, make_batch, optimize_ppo

DEFAULT = ROOT / "configs/visual_framing.yaml"
SCHEMA = "visual-framing-v1"


def load_config(path):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    camera = CameraIntrinsics(**config["camera"])
    scene, train, ev = (config[key] for key in ("scene", "training", "evaluation"))
    for value in (scene["steps"], train["history"], train["envs"], train["rounds_per_course"],
                  train["segment_steps"], train["imitation_batch_size"], ev["episodes_per_seed"]):
        if type(value) is not int or value < 1:
            raise ValueError("Step, history and batch counts must be positive integers")
    if type(train["imitation_updates"]) is not int or train["imitation_updates"] < 0:
        raise ValueError("Imitation updates must be a nonnegative integer")
    for key in ("dt", "center_deg", "max_rate_deg_s", "limit_deg", "response_s"):
        if not 0 < scene[key] < math.inf:
            raise ValueError(f"Invalid scene setting: {key}")
    for key in ("kp", "kd"):
        if not 0 <= config["teacher"][key] < math.inf:
            raise ValueError(f"Invalid PD setting: {key}")
    if not 0 <= config["teacher"]["mix"] <= 1:
        raise ValueError("Teacher mix must be in [0, 1]")
    if not 0 < train["imitation_lr"] < math.inf or not all(0 <= train[k] <= 1 for k in ("gamma", "lam")):
        raise ValueError("Invalid visual training rate or discount")
    if not config["courses"] or not config["holdout"]:
        raise ValueError("Provide a nonempty curriculum and holdout")
    courses = config["courses"] + config["holdout"]
    identifiers = [c["id"] for c in courses]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Visual course IDs must be unique")
    for course in courses:
        if not isinstance(course["id"], str) or not course["id"].replace("_", "").isalnum():
            raise ValueError("Use alphanumeric course IDs with optional underscores")
        if course["motion"] not in MOTIONS or course["axes"] not in (1, 2):
            raise ValueError("Invalid visual course type")
        for key in ("offset_deg", "amplitude_deg", "noise_px"):
            if not 0 <= course[key] < math.inf:
                raise ValueError(f"Invalid course setting: {key}")
        for key in ("dropout", "min_centered", "min_visible", "pass_rate"):
            if not 0 <= course.get(key, 1) <= 1:
                raise ValueError(f"Invalid course fraction: {key}")
    if any("pass_rate" not in c for c in config["courses"]):
        raise ValueError("Every training level needs a promotion rate")
    val, hold = ev["validation_seeds"], ev["holdout_seeds"]
    if (not val or not hold or len(set(val + hold)) != len(val + hold)
            or any(type(seed) is not int or not 0 <= seed < 1_000_000 for seed in val + hold)):
        raise ValueError("Provide distinct validation and holdout seeds below 1,000,000")
    return camera, config


def identity(args, mode):
    sources = [
        Path(__file__), *(ROOT / "pursuit_rl/vision").glob("*.py"),
        ROOT / "pursuit_rl/learning/ppo.py", ROOT / "pursuit_rl/learning/buffers.py",
        ROOT / "pursuit_rl/evaluation/pairing.py", ROOT / "pursuit_rl/simulation/torch_device.py",
    ]
    return {"schema": SCHEMA, "configuration_sha256": file_sha256(args.config), "critic": mode,
            "code": {p.relative_to(ROOT).as_posix(): file_sha256(p) for p in sorted(sources)}}


@contextmanager
def output_lock(directory):
    with (directory / ".visual.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another visual experiment is writing {directory}") from error
        yield


def save_checkpoint(path, model, run, progress, cursor):
    temporary = path.with_suffix(".tmp")
    torch.save({"identity": run, "model": cpu_state(model.state_dict()),
                "actor_optimizer": cpu_state(model.actor_optimizer.state_dict()),
                "critic_optimizer": cpu_state(model.critic_optimizer.state_dict()),
                "progress": progress, "cursor": cursor}, temporary)
    temporary.replace(path)


def score_only(result):
    return {key: value for key, value in result.items() if key != "episodes"}


def heldout(args, camera, config, model, progress, run):
    results = {}
    for course in config["courses"] + config["holdout"]:
        progress["current"] = "冻结评估 · " + course["id"]
        publish(args.out, progress)
        result = evaluate(camera, config, course, model, args.device, config["evaluation"]["holdout_seeds"], progress["smoke"])
        course_report = score_only(result)
        results[course["id"]] = course_report
        progress.setdefault("holdout", {})[course["id"]] = course_report
        write_json(args.out / "holdout" / f"{course['id']}.json", result)
        publish(args.out, progress)
    write_json(args.out / "comparison.json", {"identity": run, "passed": progress["passed"],
                                             "training_status": progress["training_status"], "courses": results})


def train(args, camera, config):
    run = dict(identity(args, args.critic), seed=args.seed, smoke=args.smoke, device=str(args.device),
               torch=str(torch.__version__))
    manifest, checkpoint = args.out / "launch.json", args.out / "latest.pt"
    if manifest.exists() and (not args.resume or read_json(manifest) != run):
        raise ValueError("Use --resume with the original configuration, or use a new output directory")
    if args.resume and not checkpoint.is_file():
        raise ValueError("--resume needs a checkpoint")
    torch.manual_seed(args.seed)
    model = create_policy(config, args.critic, args.device)
    tr = config["training"].copy()
    if args.smoke:
        tr.update(envs=2, rounds_per_course=1, segment_steps=4, imitation_updates=1, imitation_batch_size=8)
    limit = tr["rounds_per_course"]
    cursor = (0, 0)
    result = {"status": "running", "current": "准备", "smoke": args.smoke, "passed": [],
              "completed_rounds": 0, "planned_rounds": len(config["courses"]) * limit, "validation": {}}
    if args.resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["identity"] != run:
            raise ValueError("Checkpoint identity mismatch")
        model.load_state_dict(saved["model"])
        model.actor_optimizer.load_state_dict(saved["actor_optimizer"])
        model.critic_optimizer.load_state_dict(saved["critic_optimizer"])
        result, cursor = saved["progress"], saved["cursor"]
    else:
        write_json(manifest, run)
        save_checkpoint(checkpoint, model, run, result, cursor)
    result["status"] = "running"
    outcome = "smoke" if args.smoke else "curriculum_passed"
    try:
        for index in range(cursor[0], len(config["courses"])):
            course = config["courses"][index]
            name = course["id"]
            start = cursor[1] if index == cursor[0] else 0
            passed = False
            for round_ in range(start, limit):
                seed = 10_000_000 + args.seed * 1_000_000 + index * limit * 2 + round_ * 2
                torch.manual_seed(seed)
                result["current"] = f"{name} · {round_ + 1}/{limit} · PD 示范"
                publish(args.out, result)
                print(result["current"], flush=True)
                demo = make_batch(camera, config, course, tr["envs"], seed, args.device, args.smoke)
                data, labels = collect_dagger(model, demo, config["teacher"])
                imitation = fit_dagger(model, data, labels, tr)
                result["current"] = f"{name} · {round_ + 1}/{limit} · PPO"
                publish(args.out, result)
                task = make_batch(camera, config, course, tr["envs"], seed + 1, args.device, args.smoke)
                ppo = optimize_ppo(model, task, args.critic, tr)
                result["current"] = f"{name} · {round_ + 1}/{limit} · 开发集评估"
                publish(args.out, result)
                evaluation = evaluate(camera, config, course, model, args.device,
                                      config["evaluation"]["validation_seeds"], args.smoke)
                write_json(args.out / "validation" / name / f"round_{round_ + 1}.json",
                           {"imitation": imitation, "ppo": ppo, **evaluation})
                result["validation"][name] = score_only(evaluation)
                result["completed_rounds"] += 1
                rate = evaluation["methods"]["student"]["success_rate"]
                passed = args.smoke or rate >= course["pass_rate"]
                if passed and not args.smoke:
                    result["passed"].append(name)
                next_cursor = (index + 1, 0) if passed else (index, round_ + 1)
                cursor = next_cursor
                save_checkpoint(checkpoint, model, run, result, cursor)
                publish(args.out, result)
                print(f"{name} · student={rate:.1%} · promote={passed} · smoke={args.smoke}", flush=True)
                if passed:
                    break
            if not passed:
                outcome = "gate_not_met"
                break
        result["training_status"] = outcome
        heldout(args, camera, config, model, result, run)
        result.update(status="completed", current=outcome)
    except (Exception, KeyboardInterrupt):
        result["status"] = "interrupted" if isinstance(sys.exc_info()[1], KeyboardInterrupt) else "failed"
        publish(args.out, result)
        raise
    save_checkpoint(checkpoint, model, run, result, cursor)
    publish(args.out, result)


def compare_checkpoint(args, camera, config):
    data = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    run = data["identity"]
    current = identity(args, run["critic"])
    if any(run[key] != value for key, value in current.items()) or run["smoke"]:
        raise ValueError("A matching, non-smoke visual checkpoint is required")
    model = create_policy(config, run["critic"], args.device, train=False)
    model.load_state_dict(data["model"])
    saved = data["progress"]
    progress = {"status": "running", "smoke": False, "passed": saved["passed"],
                "completed_rounds": 0, "planned_rounds": 0, "training_status": "frozen_checkpoint"}
    heldout(args, camera, config, model, progress, run)
    progress.update(status="completed", current="frozen_checkpoint")
    publish(args.out, progress)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "evaluate", "detections"))
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--input", type=Path, help="JSONL for offline detection inspection")
    parser.add_argument("--critic", choices=("asymmetric", "symmetric"), default="asymmetric")
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    camera, config = load_config(args.config)
    if args.command == "detections":
        if args.input is None:
            parser.error("detections requires --input")
        with args.input.open(encoding="utf-8") as stream:
            for result in read_detection_features(stream, camera):
                print(json.dumps(result, allow_nan=False))
        return 0
    if args.out is None or not 0 <= args.seed < 100_000:
        parser.error("Provide --out and a seed from 0 to 99,999")
    if args.command == "evaluate" and (args.checkpoint is None or args.smoke or args.resume):
        parser.error("evaluate requires a full --checkpoint and a separate output directory")
    args.device = torch.device(args.device)
    if args.device.type not in ("cpu", "cuda") or (args.device.type == "cuda" and not torch.cuda.is_available()):
        parser.error("Select CPU or an available CUDA device")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    with output_lock(args.out), capture_log(args.out):
        try:
            if args.command == "train":
                train(args, camera, config)
            elif (args.out / "launch.json").exists() or (args.out / "comparison.json").exists():
                raise ValueError("Use a new output directory for frozen evaluation")
            else:
                compare_checkpoint(args, camera, config)
        except KeyboardInterrupt:
            return 130
        except Exception:
            traceback.print_exc()
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
