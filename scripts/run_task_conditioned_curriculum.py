"""Train/evaluate task-conditioned DAgger + PPO with explicitly separate PD roles."""

import argparse
from contextlib import contextmanager
import fcntl
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import yaml

from pursuit_rl.curriculum.controllers import teacher_for
from pursuit_rl.curriculum.task_conditioned import (
    CourseFactory, OBSERVATION_DIM, SCHEMA, configuration_hash, load_experiment,
)
from pursuit_rl.learning.ppo import AsymmetricPPO
from pursuit_rl.training.task_conditioned import (
    DAggerReplay, collect_dagger, evaluate_method, fit_imitation,
    model_configuration, ppo_episode, summarize_rows, train,
)
from run_cooperative_v2 import prepare_runner

DEFAULT = ROOT / "configs/task_conditioned/19_dagger_ppo_59.yaml"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def code_identity():
    paths = [Path(__file__), ROOT / "pursuit_rl/learning/ppo.py", ROOT / "pursuit_rl/learning/buffers.py",
             ROOT / "pursuit_rl/simulation/torch_backend.py", ROOT / "pursuit_rl/simulation/rescue_control.py",
             ROOT / "pursuit_rl/training/task_conditioned.py", ROOT / "pursuit_rl/config/defaults.yaml",
             ROOT / "pursuit_rl/config/schema.py", ROOT / "pursuit_rl/config/rescue.py",
             ROOT / "scripts/run_cooperative_v2.py", ROOT / "scripts/cooperative_v2_runner.patch",
             ROOT / "docs/cooperative-flight/source_snapshot.zip"]
    paths.extend((ROOT / "pursuit_rl/curriculum").glob("*.py"))
    return {str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest() for path in sorted(paths)}


@contextmanager
def native_api():
    with TemporaryDirectory(prefix="task-conditioned-flight-") as temporary:
        directory = prepare_runner(Path(temporary)).parent
        sys.path.insert(0, str(directory))
        try:
            import cooperative_curriculum as api
            api.integrated.configure(ROOT)
            yield api
        finally:
            sys.path.remove(str(directory))


def paired(a, b):
    left, right = {(r["seed"], r["slot"]): r for r in a}, {(r["seed"], r["slot"]): r for r in b}
    if len(left) != len(a) or len(right) != len(b) or left.keys() != right.keys():
        raise ValueError("Evaluation methods must use identical episode identifiers")
    pairs = [(row, right[key]) for key, row in left.items()]
    return {"episodes": len(pairs),
            "student_only_successes": sum(x["success"] and not y["success"] for x, y in pairs),
            "baseline_only_successes": sum(y["success"] and not x["success"] for x, y in pairs),
            "both_successes": sum(x["success"] and y["success"] for x, y in pairs)}


def evaluation(args, factory, fingerprint):
    checkpoint_bytes = args.checkpoint.read_bytes()
    saved = torch.load(BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    if saved.get("schema") != SCHEMA or saved["identity"]["configuration_sha256"] != fingerprint:
        raise ValueError("Checkpoint and resolved experiment differ")
    if saved["identity"]["code"] != code_identity():
        raise ValueError("Evaluation code differs from checkpoint provenance")
    if saved["identity"]["smoke"]:
        raise ValueError("Smoke checkpoints cannot be reported as full experiments")
    model = AsymmetricPPO(OBSERVATION_DIM, OBSERVATION_DIM, saved["model_config"], device=args.device, create_optimizers=False)
    model.load_state_dict(saved["model"])
    model.eval()
    split = factory.experiment["evaluation"][args.split]
    indices = [course.index for course in factory.courses if not args.level or course.name in args.level]
    if args.level and set(args.level) != {factory.courses[i].name for i in indices}:
        raise ValueError("Unknown --level")
    methods = ["student", *factory.experiment["baselines"]["methods"]]
    identity = {"checkpoint_sha256": sha256(checkpoint_bytes).hexdigest(),
                "configuration_sha256": fingerprint, "split": args.split,
                "methods": methods, "device": args.device, "code": code_identity(),
                "training_seed": saved["identity"]["seed"],
                "training_status": saved["progress"]["status"],
                "passed_course_count": len(saved["progress"]["passed"]),
                "torch_version": str(torch.__version__)}
    shard, total = map(int, args.shard.split("/"))
    if not 1 <= shard <= total:
        raise ValueError("--shard must be k/n with 1 <= k <= n")
    jobs = [(index, seed) for index in indices for seed in split["seeds"]]
    for index, seed in jobs[shard - 1::total]:
        course = factory.courses[index]
        path = args.out / "rounds" / course.name / f"{seed}.json"
        if path.exists():
            existing = json.loads(path.read_text())
            if existing["identity"] != identity:
                raise ValueError(f"Existing evaluation identity differs: {path}")
            continue
        records = {}
        for method in methods:
            if method == "goal_pd" and course.family != "reach":
                continue
            records[method] = evaluate_method(factory, model, index, seed, split["episodes_per_seed"], method)
            print("EVALUATED", course.name, seed, method, records[method]["summary"]["success_rate"], flush=True)
        if len({record["initial_state_sha256"] for record in records.values()}) != 1:
            raise RuntimeError("Paired controllers received different initial scenarios")
        write_json(path, {"identity": identity, "course": course.name, "family": course.family,
                          "horizon_s": duration(factory, index), "seed": seed, "methods": records})
    output, missing, grouped = {}, [], {}
    for index in indices:
        course = factory.courses[index]
        rows = {}
        for seed in split["seeds"]:
            path = args.out / "rounds" / course.name / f"{seed}.json"
            if not path.exists():
                missing.append([course.name, seed])
                continue
            record = json.loads(path.read_text())
            if record["identity"] != identity:
                raise ValueError("Cannot aggregate different experiment identities")
            for method, value in record["methods"].items():
                rows.setdefault(method, []).extend(value["episodes"])
        if rows:
            output[course.name] = {"family": course.family,
                "methods": {method: summarize_rows(values, duration(factory, index)) for method, values in rows.items()},
                "paired": {method: paired(rows["student"], values) for method, values in rows.items() if method != "student"}}
            for method, values in rows.items():
                aggregate = grouped.setdefault(course.family, {}).setdefault(method, {"episodes": 0, "successes": 0})
                aggregate["episodes"] += len(values)
                aggregate["successes"] += sum(row["success"] for row in values)
    for family in grouped.values():
        for value in family.values():
            value["success_rate"] = value["successes"] / value["episodes"]
    # Each shard writes its own index; raw (level, seed) records are disjoint.
    name = "comparison.json" if total == 1 else f"comparison_shard_{shard}_of_{total}.json"
    write_json(args.out / name, {"identity": identity, "complete": not missing, "missing": missing,
                               "by_task": grouped, "courses": output})


def duration(factory, index):
    course = factory.courses[index]
    return factory.api.duration(course.stage, course.level)


def smoke(args, factory):
    config = factory.experiment
    torch.manual_seed(args.seed)
    model = AsymmetricPPO(OBSERVATION_DIM, OBSERVATION_DIM, model_configuration(config), device=args.device)
    replay = DAggerReplay(64)
    training = dict(config["training"], imitation_batch_size=8)
    selected = []
    for family in ("follow", "reach", "track"):
        selected.append(next(c.index for c in factory.courses if c.family == family))
    selected.extend(c.index for c in factory.courses if c.task == "moving_rendezvous")
    results = []
    for index in selected:
        task = factory.make(index, 2, 88_000_000 + index)
        obs, labels, record = collect_dagger(model, task, config["teacher"], .5, 2, 32, smoke_steps=8)
        replay.add(index, obs, labels)
        before = {key: value.detach().clone() for key, value in model.state_dict().items()}
        fit = fit_imitation(model, replay, index, training, 2)
        imitation_changed = any(not torch.equal(before[key], value) for key, value in model.state_dict().items() if key.startswith("actor."))
        task = factory.make(index, 2, 89_000_000 + index)
        ppo = ppo_episode(model, task, 4, smoke_steps=8)
        results.append({"course": factory.courses[index].name, "teacher": record,
                        "imitation": fit, "imitation_changed_actor": imitation_changed, "ppo": ppo})
        print("SMOKE", factory.courses[index].name, ppo["updates"], flush=True)
    write_json(args.out / "smoke.json", {"smoke_only": True, "device": args.device,
               "observation_dim": OBSERVATION_DIM, "results": results,
               "scope": "Short integration checks; no claim of task success or training effectiveness."})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("validate", "smoke", "train", "evaluate"))
    cli.add_argument("--experiment", type=Path, default=DEFAULT)
    cli.add_argument("--device", default="cpu", help="cpu, cuda or cuda:0; simulation and model share this device")
    cli.add_argument("--seed", type=int, default=71)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--init-legacy", type=Path, help="Transfer only matching 28D actor weights; start new curriculum at level 1")
    cli.add_argument("--through-level", type=int)
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--split", choices=("development", "holdout"), default="holdout")
    cli.add_argument("--level", action="append")
    cli.add_argument("--shard", default="1/1")
    args = cli.parse_args()
    if args.device != "cpu" and not args.device.startswith("cuda"):
        cli.error("Supported devices are cpu and CUDA")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        cli.error("CUDA requires an NVIDIA GPU and CUDA-enabled PyTorch")
    if args.action != "validate" and args.out is None:
        cli.error("--out is required")
    if args.action == "evaluate" and args.checkpoint is None:
        cli.error("evaluate requires --checkpoint")
    if args.resume and args.init_legacy:
        cli.error("--resume and --init-legacy are mutually exclusive")
    if args.seed < 0:
        cli.error("Seed must be nonnegative")
    torch.set_num_threads(1)
    experiment = load_experiment(args.experiment)
    curriculum = yaml.safe_load((ROOT / experiment["curriculum"]).read_text())
    fingerprint = configuration_hash(experiment, curriculum)
    with native_api() as api:
        factory = CourseFactory(api, experiment, curriculum, args.device)
        if args.action == "validate":
            result = []
            for course in factory.courses:
                task = factory.make(course.index, 2, 90_000_000 + course.index)
                obs = task.observe()
                teacher = teacher_for(task, experiment["teacher"])
                teacher(task)
                result.append({"level": course.index + 1, "name": course.name, "family": course.family,
                               "observation_dim": obs.shape[-1], "horizon_s": duration(factory, course.index)})
            print(json.dumps({"configuration_sha256": fingerprint, "courses": result}), flush=True)
        elif args.action == "smoke":
            smoke(args, factory)
        elif args.action == "evaluate":
            evaluation(args, factory, fingerprint)
        else:
            args.out.mkdir(parents=True, exist_ok=True)
            with (args.out / ".training.lock").open("w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                identity = {"configuration_sha256": fingerprint, "code": code_identity(),
                            "seed": args.seed, "device": args.device, "smoke": False,
                            "torch_version": str(torch.__version__),
                            "legacy_actor_sha256": sha256(args.init_legacy.read_bytes()).hexdigest() if args.init_legacy else None}
                if args.resume:
                    previous = json.loads((args.out / "launch.json").read_text())
                    identity["legacy_actor_sha256"] = previous["identity"]["legacy_actor_sha256"]
                    if previous["identity"] != identity:
                        raise ValueError("Resume launch identity differs; original manifest was preserved")
                elif (args.out / "launch.json").exists():
                    raise ValueError("Output already contains a launch; use --resume or a new directory")
                write_json(args.out / "launch.json", {"identity": identity, "experiment": experiment,
                    "curriculum": curriculum, "course_count": len(factory.courses),
                    "observation_dim": OBSERVATION_DIM, "runtime_pd": False})
                progress = train(factory, args.out, identity, args.seed, args.resume, args.through_level, legacy=args.init_legacy)
                write_json(args.out / "progress.json", progress)


if __name__ == "__main__":
    main()
