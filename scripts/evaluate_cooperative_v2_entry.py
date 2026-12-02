"""Evaluate one frozen cooperative policy on its blocked level and prior anchors."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from run_cooperative_v2 import CONFIG, REPO, prepare_runner


def anchor_indices(curriculum, count):
    latest = {}
    for index, (stage, level) in enumerate(curriculum.levels[:count]):
        group = stage["id"], level.get("task", stage.get("task"))
        latest[group] = index
    return sorted({count - 1, *latest.values()})


def accepted_anchors(curriculum, progress):
    count = progress["accepted_level_count"]
    names = [level["id"] for _, level in curriculum.levels]
    if (
        progress["status"] != "stopped_at_gate"
        or not 0 < count < len(names)
        or progress["blocked_level"] != names[count]
    ):
        raise ValueError("Progress does not identify a stopped level after an accepted prefix")
    accepted = progress["levels"][:count]
    if (
        [entry["level"] for entry in accepted] != names[:count]
        or any(not entry["passed"] for entry in accepted)
    ):
        raise ValueError("Progress does not match the accepted prefix in the curriculum")
    indices = anchor_indices(curriculum, count)
    baselines = {
        index: accepted[index]["checks"][-1]["current"] for index in indices
    }
    return count, baselines


def passes_level(metrics, settings):
    return (
        metrics["successes"] >= settings["minimum_successes_per_level"]
        and metrics["boundary_exits"] <= settings["max_boundary_exits"]
        and metrics["spacing_safety_stops"] <= settings["max_spacing_safety_stops"]
    )


def paired_comparison(actor_rows, pd_rows):
    actor = {(row["seed"], row["slot"]): row for row in actor_rows}
    pd = {(row["seed"], row["slot"]): row for row in pd_rows}
    if len(actor) != len(actor_rows) or len(pd) != len(pd_rows) or actor.keys() != pd.keys():
        raise ValueError("Actor and PD evaluations do not have matching episode identifiers")
    pairs = [(row, pd[key]) for key, row in actor.items()]
    result = {
        "episodes": len(pairs),
        "actor_only_successes": sum(a["success"] and not b["success"] for a, b in pairs),
        "pd_only_successes": sum(b["success"] and not a["success"] for a, b in pairs),
    }
    successful = [(a, b) for a, b in pairs if a["success"] and b["success"]]
    result["both_successes"] = len(successful)
    key = "path_error_p95_m"
    deltas = [a[key] - b[key] for a, b in successful if key in a and key in b]
    if deltas:
        result["median_actor_minus_pd_path_error_p95_m"] = median(deltas)
        result["actor_lower_path_error_count"] = sum(delta < 0 for delta in deltas)
        result["pd_lower_path_error_count"] = sum(delta > 0 for delta in deltas)
    key = "arrival_time_s"
    arrival_deltas = [
        a[key] - b[key] for a, b in successful
        if a.get(key) is not None and b.get(key) is not None
    ]
    if arrival_deltas:
        result["median_actor_minus_pd_arrival_time_s"] = median(arrival_deltas)
    return result


def score_split(
    curriculum, actor, blocked, baselines, seeds, settings, previous_ok,
    compare_pd=False,
):
    count = settings["episodes_per_seed_per_level"]
    current, current_rows = curriculum.score(actor, blocked, seeds, count)
    previous = {}
    for index, baseline in baselines.items():
        _, level = curriculum.levels[index]
        score, _ = curriculum.score(actor, index, seeds, count)
        if baseline is None:
            passed = passes_level(score, settings)
        else:
            passed = previous_ok(
                score, baseline, settings, "max_extra_old_course_failures_per_64_episodes"
            )
        row = {"passed": passed, "metrics": score}
        if baseline is not None:
            row["accepted_development_baseline"] = baseline
            key = "median_path_error_p95_m"
            if key in baseline and key in score:
                row["delta_median_path_error_p95_m"] = score[key] - baseline[key]
        previous[level["id"]] = row
    current_ok = passes_level(current, settings)
    result = {
        "seeds": list(seeds),
        "passed": current_ok and all(row["passed"] for row in previous.values()),
        "current": {"passed": current_ok, "metrics": current},
        "previous": previous,
    }
    if compare_pd:
        pd_score, pd_rows = curriculum.score(None, blocked, seeds, count)
        result["pd_baseline"] = {
            "passed": passes_level(pd_score, settings),
            "metrics": pd_score,
            "paired": paired_comparison(current_rows, pd_rows),
        }
    return result


def evaluate(args, utilities, torch):
    config_sha = sha256(args.config.read_bytes()).hexdigest()
    progress = json.loads((args.run_dir / "progress.json").read_text())
    checkpoint_path = args.run_dir / "last_accepted.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (
        checkpoint.get("schema") != "cooperative-flight-course-checkpoint-v1"
        or checkpoint.get("config_sha256") != config_sha
        or checkpoint.get("training_seed") != progress["seed"]
        or checkpoint.get("accepted_level_count") != progress["accepted_level_count"]
    ):
        raise ValueError("Checkpoint, curriculum and progress do not describe the same accepted run")
    curriculum = utilities.Curriculum(
        SimpleNamespace(
            repo=REPO, config=args.config, action_context=checkpoint.get("action_context", False)
        ),
        evaluation_checkpoint=checkpoint,
    )
    blocked, baselines = accepted_anchors(curriculum, progress)
    settings = curriculum.evaluation["development"]
    development = settings["seeds"]
    confirmation = args.confirmation_seeds
    occupied = (
        set(development)
        | set(curriculum.evaluation["independent_holdout"]["seeds"])
        | set(curriculum.train["training_seeds"])
    )
    if (
        len(confirmation) != len(development)
        or len(set(confirmation)) != len(confirmation)
        or occupied.intersection(confirmation)
    ):
        raise ValueError("Confirmation must use the same number of distinct unused seeds")
    actor = curriculum.new_policy(progress["seed"])
    actor.load_state_dict(checkpoint["model"])
    actor.eval()
    results = {}
    for name, seeds, anchors in (
        ("development", development, baselines),
        ("confirmation", confirmation, dict.fromkeys(baselines)),
    ):
        results[name] = score_split(
            curriculum,
            actor,
            blocked,
            anchors,
            seeds,
            settings,
            utilities.previous_ok,
            compare_pd=args.compare_pd,
        )
        print(f"{name}: passed={results[name]['passed']}", flush=True)
    return {
        "training_seed": progress["seed"],
        "accepted_level_count": blocked,
        "blocked_level": progress["blocked_level"],
        "checkpoint_sha256": sha256(checkpoint_path.read_bytes()).hexdigest(),
        "curriculum_sha256": config_sha,
        "confirmation_previous_gate": "absolute_level_gate",
        "passes_frozen_entry_check": all(result["passed"] for result in results.values()),
        **results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument(
        "--confirmation-seeds", type=int, nargs="+", default=[319501, 319502]
    )
    parser.add_argument(
        "--compare-pd", action="store_true",
        help="Compare the blocked level with the nominal PD baseline on both scene sets",
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"output already exists: {args.out}")
    import torch

    torch.set_num_threads(1)
    with TemporaryDirectory(prefix="cooperative-v2-evaluation-") as directory:
        runner = prepare_runner(Path(directory))
        sys.path.insert(0, str(runner.parent))
        import cooperative_curriculum as utilities

        result = evaluate(args, utilities, torch)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(f"passes_frozen_entry_check={result['passes_frozen_entry_check']}", flush=True)
    print(args.out)


if __name__ == "__main__":
    main()
