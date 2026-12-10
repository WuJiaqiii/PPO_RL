"""Train/evaluate visual detection-only rendezvous with direct CTBR control."""

import argparse
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import yaml

from pursuit_rl.artifacts.io import file_sha256, read_json, write_json
from pursuit_rl.curriculum.controllers import teacher_for
from pursuit_rl.curriculum.native_runtime import native_api
from pursuit_rl.curriculum.task_conditioned import (
    CourseFactory,
    configuration_hash,
    load_experiment,
)
from pursuit_rl.curriculum.visual_rendezvous import (
    ACTION_DIM,
    CRITIC_DIM,
    OBSERVATION_DIM,
    SCHEMA,
)
from pursuit_rl.learning.ppo import AsymmetricPPO
from pursuit_rl.training.task_conditioned import DAggerReplay, fit_imitation
from pursuit_rl.training.visual_rendezvous import (
    collect_dagger_visual,
    evaluate_visual,
    model_configuration,
    ppo_episode_visual,
    train_visual,
)

DEFAULT = ROOT / "configs/visual_rendezvous/20_visual_ctbr_12.yaml"


def code_identity():
    paths = [
        Path(__file__),
        ROOT / "docs/cooperative-flight/source_snapshot.zip",
        ROOT / "scripts/cooperative_v2_runner.patch",
        ROOT / "pursuit_rl/learning/ppo.py",
        ROOT / "pursuit_rl/learning/buffers.py",
        ROOT / "pursuit_rl/evaluation/pairing.py",
        ROOT / "pursuit_rl/artifacts/io.py",
        ROOT / "pursuit_rl/simulation/torch_backend.py",
        ROOT / "pursuit_rl/simulation/torch_device.py",
        ROOT / "pursuit_rl/simulation/rescue_control.py",
        ROOT / "pursuit_rl/curriculum/controllers.py",
        ROOT / "pursuit_rl/curriculum/rewards.py",
        ROOT / "pursuit_rl/curriculum/task_conditioned.py",
        ROOT / "pursuit_rl/curriculum/visual_rendezvous.py",
        ROOT / "pursuit_rl/perception/monocular.py",
        ROOT / "pursuit_rl/training/task_conditioned.py",
        ROOT / "pursuit_rl/training/visual_rendezvous.py",
    ]
    return {
        str(path.relative_to(ROOT)): file_sha256(path)
        for path in sorted(paths)
    }


@contextmanager
def output_lock(directory):
    with (directory / ".visual_rendezvous.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                f"Another visual rendezvous run is writing {directory}"
            ) from error
        yield


def smoke(args, factory, experiment):
    torch.manual_seed(args.seed)
    model = AsymmetricPPO(
        OBSERVATION_DIM,
        CRITIC_DIM,
        model_configuration(experiment),
        device=args.device,
    )
    replay = DAggerReplay(64)
    training = dict(experiment["training"], imitation_batch_size=8)
    selected = []
    for task in ("fixed_rendezvous", "moving_rendezvous"):
        selected.append(next(c.index for c in factory.courses if c.task == task))
    results = []
    for index in selected:
        task = factory.make(index, 2, 88_000_000 + index)
        obs, labels, record = collect_dagger_visual(
            model,
            task,
            experiment["teacher"],
            0.5,
            2,
            32,
            smoke_steps=8,
        )
        replay.add(index, obs, labels)
        before = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
        }
        fit = fit_imitation(model, replay, index, training, 2)
        imitation_changed = any(
            not torch.equal(before[key], value)
            for key, value in model.state_dict().items()
            if key.startswith("actor.")
        )
        task = factory.make(index, 2, 89_000_000 + index)
        ppo = ppo_episode_visual(model, task, 4, smoke_steps=8)
        results.append(
            {
                "course": factory.courses[index].name,
                "teacher": record,
                "imitation": fit,
                "imitation_changed_actor": imitation_changed,
                "ppo": ppo,
            }
        )
        print("SMOKE", factory.courses[index].name, ppo["updates"], flush=True)
    write_json(
        args.out / "smoke.json",
        {
            "smoke_only": True,
            "device": args.device,
            "observation_dim": OBSERVATION_DIM,
            "critic_dim": CRITIC_DIM,
            "action_dim": ACTION_DIM,
            "results": results,
            "scope": "Short integration checks; no claim of task success or training effectiveness.",
        },
    )


def validate(args, factory, experiment):
    released = []
    for course in factory.courses:
        task = factory.make(course.index, 2, 90_000_000 + course.index)
        observation = task.observe()
        critic = task.critic_observe()
        if bool(experiment["teacher"].get("visual", True)):
            action = task.visual_pd()
        else:
            teacher = teacher_for(task, experiment["teacher"])
            from pursuit_rl.simulation.rescue_control import action_to_ctbr

            action = action_to_ctbr(
                task.native.plant,
                teacher(task),
                task.native.profile,
            )
        if not action.isfinite().all():
            raise ValueError(f"Nonfinite teacher action on {course.name}")
        released.append(
            {
                "level": course.index + 1,
                "name": course.name,
                "task": course.task,
                "observation_dim": observation.shape[-1],
                "critic_dim": critic.shape[-1],
                "action_dim": action.shape[-1],
                "horizon_s": factory.api.duration(course.stage, course.level),
            }
        )
    print(
        json.dumps(
            {
                "schema": SCHEMA,
                "configuration_sha256": configuration_hash(
                    experiment,
                    yaml.safe_load(
                        (ROOT / experiment["curriculum"]).read_text(
                            encoding="utf-8"
                        )
                    ),
                ),
                "courses": released,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("validate", "smoke", "train", "evaluate")
    )
    parser.add_argument("--experiment", type=Path, default=DEFAULT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--through-level", type=int)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument(
        "--split", choices=("development", "holdout"), default="holdout"
    )
    parser.add_argument(
        "--levels",
        help="Comma-separated 1-based course levels for evaluate, e.g. 1,2,3",
    )
    args = parser.parse_args()
    if args.levels is not None:
        try:
            parsed = sorted({int(part) for part in args.levels.split(",")})
        except ValueError as error:
            parser.error("--levels must be comma-separated integers")
        if not parsed or parsed[0] < 1:
            parser.error("--levels must use positive 1-based course levels")
        args.levels = parsed
    if args.device != "cpu" and not args.device.startswith("cuda"):
        parser.error("Supported devices are cpu and CUDA")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requires an NVIDIA GPU and CUDA-enabled PyTorch")
    if args.action != "validate" and args.out is None:
        parser.error("--out is required")
    if args.action == "evaluate" and args.checkpoint is None:
        parser.error("evaluate requires --checkpoint")
    if args.action == "evaluate" and args.resume:
        parser.error("evaluate does not resume")
    if args.seed < 0:
        parser.error("Seed must be nonnegative")
    torch.set_num_threads(1)
    experiment = load_experiment(args.experiment)
    curriculum = yaml.safe_load(
        (ROOT / experiment["curriculum"]).read_text(encoding="utf-8")
    )
    fingerprint = configuration_hash(experiment, curriculum)
    code = code_identity()
    identity = {
        "configuration_sha256": fingerprint,
        "code": code,
        "seed": args.seed,
        "device": args.device,
        "smoke": False,
        "torch_version": str(torch.__version__),
    }
    with native_api() as api:
        factory = CourseFactory(api, experiment, curriculum, args.device)
        if args.action == "validate":
            validate(args, factory, experiment)
            return
        if args.action == "smoke":
            smoke(args, factory, experiment)
            return
        args.out.mkdir(parents=True, exist_ok=True)
        with output_lock(args.out):
            if args.action == "evaluate":
                evaluate_visual(args, factory, fingerprint, code)
                return
            if args.resume:
                previous = read_json(args.out / "launch.json")
                if previous["identity"] != identity:
                    raise ValueError(
                        "Resume identity differs; original manifest preserved"
                    )
            elif (args.out / "launch.json").exists():
                raise ValueError(
                    "Output already contains a launch; use --resume or a new directory"
                )
            write_json(
                args.out / "launch.json",
                {
                    "identity": identity,
                    "experiment": experiment,
                    "curriculum": curriculum,
                    "course_count": len(factory.courses),
                    "observation_dim": OBSERVATION_DIM,
                    "critic_dim": CRITIC_DIM,
                    "action_dim": ACTION_DIM,
                    "visual": True,
                },
            )
            progress = train_visual(
                factory,
                args.out,
                identity,
                args.seed,
                args.resume,
                args.through_level,
            )
            write_json(args.out / "progress.json", progress)


if __name__ == "__main__":
    main()
