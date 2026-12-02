"""Compare 15 m/s retention methods at the V2 17.5 m/s simulated route."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from continue_cooperative_v2 import digest, read_json, write_json
from evaluate_cooperative_v2_entry import accepted_anchors
from run_cooperative_ablation import make_report
from run_cooperative_v2 import CONFIG, REPO, prepare_runner


EXPERIMENT = REPO / "configs/cooperative_ablations/04_speed175_retention.json"


def read_experiment(path):
    plan = read_json(path)
    if (
        plan.get("schema") != "cooperative-v2-speed175-retention-v1"
        or plan.get("level") != "speed_straight_175"
        or plan.get("previous_level") != "speed_straight_15"
    ):
        raise ValueError("Expected the V2 15 to 17.5 m/s retention experiment")
    if any(
        type(value) is not int or value < 1
        for value in (
            plan["rollout_seed_base"], plan["replicate_seed_stride"],
            *(plan["imitation"][key] for key in (
                "rounds", "rollout_episodes", "fit_batch_size", "updates_per_round",
            )),
        )
    ):
        raise ValueError("Expected positive integer seed settings and imitation budgets")
    for arm in ("A", "B", "C"):
        replay = plan["arms"][arm]
        shift = replay["preceding_replay_shift"]
        if type(shift) is not int or shift < 0 or replay["preceding_labels"] not in (
            "pd", "frozen_actor",
        ):
            raise ValueError(f"Invalid replay settings for arm {arm}")
    return plan


def smoke_fit(course, candidate, index, seed, label_policy, torch):
    current_x, current_y = course.collect(index, 4, seed, max_steps=16)
    old_x, old_y = course.collect(
        index - 1, 4, seed + 719, candidate, max_steps=16, label_policy=label_policy,
    )
    if label_policy is not None:
        with torch.no_grad():
            torch.testing.assert_close(old_y, label_policy.predict_tensor(old_x))
    torch.manual_seed(seed + 17)
    return course.fit_student(
        candidate, torch.cat((current_x, old_x)), torch.cat((current_y, old_y)), 1
    )


def run(args, plan, utilities, torch):
    source = args.run_dir / "last_accepted.pt"
    progress = read_json(args.run_dir / "progress.json")
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    config_sha = digest(args.config)
    seed = progress["seed"]
    expected = {
        "schema": "cooperative-flight-course-checkpoint-v1",
        "config_sha256": config_sha,
        "training_seed": seed,
        "accepted_level_count": progress["accepted_level_count"],
        "action_context": True,
        "observation_dim": utilities.OBS_DIM + 3,
    }
    if any(checkpoint.get(key) != value for key, value in expected.items()):
        raise ValueError("Expected the accepted 28-feature checkpoint and its matching YAML and progress")

    fit = plan["imitation"]
    context = SimpleNamespace(
        repo=REPO, config=args.config, reference=args.reference,
        fit_device=args.fit_device, action_context=True,
        rollout_episodes=fit["rollout_episodes"], fit_batch_size=fit["fit_batch_size"],
        fit_updates_per_round=fit["updates_per_round"],
    )
    course = utilities.Curriculum(
        context, evaluation_checkpoint=checkpoint if args.smoke else None
    )
    index, dev_baselines = accepted_anchors(course, progress)
    if (
        course.levels[index][1]["id"] != plan["level"]
        or course.levels[index - 1][1]["id"] != plan["previous_level"]
    ):
        raise ValueError("Expected the 15 m/s checkpoint blocked at 17.5 m/s")

    dev = course.evaluation["development"]
    confirmation = plan["confirmation_seeds"]
    occupied = set(dev["seeds"] + course.evaluation["independent_holdout"]["seeds"])
    occupied.update(course.train["training_seeds"])
    original_launch = args.run_dir / "launch.json"
    if original_launch.is_file():
        occupied.update(read_json(original_launch).get("confirmation_seeds", []))
    if (
        not all(type(value) is int and value >= 0 for value in confirmation)
        or len(confirmation) != len(dev["seeds"])
        or len(set(confirmation)) != len(confirmation)
        or occupied.intersection(confirmation)
    ):
        raise ValueError("Confirmation needs the same number of fresh seeds as development")

    first_seed = (
        plan["rollout_seed_base"] + seed * 10000 + index * 100 + 1
        + args.replicate * plan["replicate_seed_stride"]
    )
    # Four replay pools use the same per-group seed offsets in all three arms.
    rollout_seeds = {
        first_seed + step + 719 * group
        for step in range(fit["rounds"])
        for group in range(4)
    }
    if rollout_seeds.intersection(occupied.union(confirmation)):
        raise ValueError("Rollout seeds must be disjoint from evaluation and training identifiers")

    incumbent = course.new_policy(seed)
    incumbent.load_state_dict(checkpoint["model"])
    incumbent.eval()
    incumbent.requires_grad_(False)
    candidate = course.new_policy(seed)
    candidate.load_state_dict(checkpoint["model"])
    arm = plan["arms"][args.arm]
    label_policy = incumbent if arm["preceding_labels"] == "frozen_actor" else None

    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "arm": args.arm,
        "training_seed": seed,
        "rollout_replicate": args.replicate,
        "first_rollout_seed": first_seed,
        "checkpoint_sha256": digest(source),
        "curriculum_sha256": config_sha,
        "fit_device": args.fit_device,
        "action_context": True,
        "smoke": args.smoke,
        "experiment": plan,
    }
    write_json(args.out / "launch.json", manifest)
    if args.smoke:
        stats = smoke_fit(course, candidate, index, first_seed, label_policy, torch)
        write_json(args.out / "training.json", [stats])
        print(f"SMOKE arm={args.arm} {stats}", flush=True)
        return

    training = []
    for iteration in range(fit["rounds"]):
        stats = course.round(
            candidate, index, iteration, first_seed + iteration,
            previous_anchor_indices=tuple(dev_baselines),
            preceding_replay_shift=arm["preceding_replay_shift"],
            preceding_label_policy=label_policy,
        )
        training.append({"round": iteration + 1, **stats})
        write_json(args.out / "training.json", training)
        print(f"ROUND arm={args.arm} round={iteration + 1} {stats}", flush=True)

    utilities.fixed.archive(args.out / "candidate.pt", {
        **manifest,
        "schema": "cooperative-v2-retention-candidate-v1",
        "model": candidate.state_dict(),
        "model_config": course.model_config,
        "profile": course.profile,
        "observation_dim": course.observation_dim,
    })
    results = make_report(
        course, index, candidate, incumbent, dev_baselines, dev, confirmation, utilities
    )
    write_json(args.out / "comparison.json", {
        **manifest,
        **results,
        "passes_both_gates": all(result["passes_course_gate"] for result in results.values()),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=EXPERIMENT)
    parser.add_argument("--arm", choices=("A", "B", "C"), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--fit-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--replicate", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.replicate < 0:
        parser.error("--replicate must be nonnegative")
    plan = read_experiment(args.experiment)

    import torch

    torch.set_num_threads(1)
    sys.path.insert(0, str(REPO))
    with TemporaryDirectory(prefix="cooperative-retention-") as directory:
        runner = prepare_runner(Path(directory))
        sys.path.insert(0, str(runner.parent))
        import cooperative_curriculum as utilities

        run(args, plan, utilities, torch)


if __name__ == "__main__":
    main()
