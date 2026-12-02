"""Continue a gated V2 course and run the complete paired PD holdout."""

import argparse
import copy
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from evaluate_cooperative_v2_entry import (
    accepted_anchors,
    anchor_indices,
    paired_comparison,
    passes_level,
    score_split,
)
from run_cooperative_v2 import CONFIG, REPO, prepare_runner


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class EvaluationCache:
    def __init__(self, curriculum):
        self.curriculum = curriculum
        self.levels = curriculum.levels
        self.scores = {}

    def score(self, actor, index, seeds, count):
        key = index, tuple(seeds), count
        if key not in self.scores:
            self.scores[key] = self.curriculum.score(actor, index, seeds, count)
        return self.scores[key]


def check_saved_report(report, identity, baselines, levels, settings, confirmation_seeds, previous_ok):
    if any(report.get(key) != value for key, value in identity.items()):
        raise ValueError("Entry report does not match the checkpoint, config or blocked level")
    if report.get("passes_frozen_entry_check") is not True:
        raise ValueError("Entry report does not record a passing frozen policy")
    previous = {levels[index][1]["id"]: row for index, row in baselines.items()}
    for name, seeds in (("development", settings["seeds"]), ("confirmation", confirmation_seeds)):
        split = report[name]
        expected = len(seeds) * settings["episodes_per_seed_per_level"]
        if (
            split["seeds"] != list(seeds)
            or split["current"]["metrics"]["episodes"] != expected
            or split["previous"].keys() != previous.keys()
            or not split["passed"]
            or not passes_level(split["current"]["metrics"], settings)
        ):
            raise ValueError(f"Entry report has incompatible or failing {name} results")
        for level_id, baseline in previous.items():
            row = split["previous"][level_id]
            if name == "development":
                passed = (
                    row["accepted_development_baseline"] == baseline
                    and previous_ok(
                        row["metrics"], baseline, settings,
                        "max_extra_old_course_failures_per_64_episodes",
                    )
                )
            else:
                passed = passes_level(row["metrics"], settings)
            if row["metrics"]["episodes"] != expected or not row["passed"] or not passed:
                raise ValueError(f"Entry report fails the {name} gate for {level_id}")


def gate_candidate(cache, actor, index, dev_anchors, confirm_anchors, args, utilities, candidate):
    settings = cache.curriculum.evaluation["development"]
    development = score_split(
        cache, actor, index, dev_anchors, settings["seeds"], settings, utilities.previous_ok
    )
    check = {"current": development["current"]["metrics"], "development": development}
    if development["passed"]:
        if candidate is not None:
            cache.curriculum.snapshot(candidate, actor, args.seed, index)
            check["candidate_file"] = candidate.name
        confirmation = score_split(
            cache, actor, index, confirm_anchors, args.confirmation_seeds,
            settings, utilities.previous_ok,
        )
        check["confirmation"] = confirmation
    return check


def passed(check):
    return check["development"]["passed"] and check.get("confirmation", {}).get("passed", False)


def try_level(curriculum, actor, index, record, cache, dev_anchors, confirm_anchors, args, utilities, saved_report):
    def record_check(check, step):
        record["checks"].append({"round": step, **check})
        status = passed(check)
        print(f"ENTRY level={record['level']} round={step} passed={status}", flush=True)
        return status

    if saved_report is not None:
        entry = {
            "current": saved_report["development"]["current"]["metrics"],
            "development": saved_report["development"],
            "confirmation": saved_report["confirmation"],
            "source": saved_report.get("source", "verified_entry_report"),
        }
    else:
        entry = gate_candidate(
            cache, actor, index, dev_anchors, confirm_anchors, args, utilities, None
        )
    if record_check(entry, 0):
        return cache, entry

    incumbent = copy.deepcopy(actor.state_dict())
    teacher_until = 2
    budget = curriculum.train["max_rounds_per_level"]
    for step in range(1, budget + 1):
        seed = 67_400_000 + args.seed * 10000 + index * 100 + step
        stats = curriculum.round(
            actor, index, step - 1, seed, restart=step <= teacher_until,
            previous_anchor_indices=tuple(dev_anchors),
        )
        record["updates"].append(stats)
        print(f"ROUND level={record['level']} round={step} {json.dumps(stats)}", flush=True)
        if step % args.check_every and step < budget:
            continue
        candidate = args.out / f"candidate_{index + 1:02d}_round_{step:02d}.pt"
        updated = EvaluationCache(curriculum)
        check = gate_candidate(
            updated, actor, index, dev_anchors, confirm_anchors, args, utilities, candidate
        )
        if record_check(check, step):
            return updated, check
        actor.load_state_dict(incumbent)
        teacher_until = step + 2
    return cache, None


def continue_levels(
    curriculum, actor, progress, start, args, utilities, saved_report,
    *, initial_confirmation_baselines=None, initial_cache=None,
):
    dev_baselines = {
        index: level["checks"][-1]["current"]
        for index, level in enumerate(progress["levels"][:start])
    }
    confirm_baselines = dict(initial_confirmation_baselines or {})
    prefix = progress["levels"][:start]
    for index, level in enumerate(prefix):
        confirmation = level["checks"][-1].get("confirmation")
        if confirmation and list(confirmation["seeds"]) == list(args.confirmation_seeds):
            confirm_baselines.setdefault(index, confirmation["current"]["metrics"])
    if saved_report is not None:
        by_name = saved_report["confirmation"]["previous"]
        for index in anchor_indices(curriculum, start):
            level_id = curriculum.levels[index][1]["id"]
            confirm_baselines.setdefault(index, by_name[level_id]["metrics"])

    progress["levels"] = prefix
    progress["status"] = "training"
    progress.pop("blocked_level", None)
    curriculum.snapshot(args.out / "last_accepted.pt", actor, args.seed, start)
    write_json(args.out / "progress.json", progress)
    cache = initial_cache if initial_cache is not None else EvaluationCache(curriculum)
    count = curriculum.evaluation["development"]["episodes_per_seed_per_level"]
    for index in range(start, len(curriculum.levels)):
        stage, level = curriculum.levels[index]
        anchors = anchor_indices(curriculum, index)
        for prior in anchors:
            if prior not in confirm_baselines:
                score, _ = cache.score(actor, prior, args.confirmation_seeds, count)
                confirm_baselines[prior] = score
        record = {"course": stage["id"], "level": level["id"], "updates": [], "checks": []}
        progress["levels"].append(record)
        cache, check = try_level(
            curriculum, actor, index, record, cache,
            {prior: dev_baselines[prior] for prior in anchors},
            {prior: confirm_baselines[prior] for prior in anchors},
            args, utilities, saved_report if index == start else None,
        )
        record["passed"] = check is not None
        if check is None:
            progress.update(status="stopped_at_gate", blocked_level=level["id"])
            write_json(args.out / "progress.json", progress)
            return False
        dev_baselines[index] = check["current"]
        confirm_baselines[index] = check["confirmation"]["current"]["metrics"]
        progress["accepted_level_count"] = index + 1
        curriculum.snapshot(args.out / "last_accepted.pt", actor, args.seed, index + 1)
        write_json(args.out / "progress.json", progress)
    return True


def write_pd_comparison(out, evaluation, levels, seed, certified):
    study = read_json(out / "study_results.json")
    student = study["reports"]["student"]["new_courses"]
    pd = study["reports"]["pd"]["new_courses"]
    rows = {}
    for stage, level in levels:
        name = level["id"]
        actor_cases = read_json(out / "holdout_cases" / f"student_{name}.json")
        pd_cases = read_json(out / "holdout_cases" / f"pd_{name}.json")
        rows[name] = {
            "course": stage["id"],
            "actor": student[name],
            "pd": pd[name],
            "paired": paired_comparison(actor_cases, pd_cases),
        }
    write_json(out / "pd_comparison.json", {
        "training_seed": seed,
        "certified": certified,
        "seeds": evaluation["seeds"],
        "episodes_per_level": len(evaluation["seeds"]) * evaluation["episodes_per_seed_per_level"],
        "levels": rows,
    })



def check_action_context_candidate(candidate, source, identity, blocked_level):
    expected = {
        "schema": "cooperative-v2-experiment-candidate-v1",
        "method": "action_context",
        "level": "speed_straight_05",
        "smoke": False,
        "training_seed": identity["training_seed"],
        "checkpoint_sha256": identity["checkpoint_sha256"],
        "curriculum_sha256": identity["curriculum_sha256"],
        "observation_dim": source["observation_dim"] + 3,
    }
    if (
        source.get("action_context")
        or blocked_level != expected["level"]
        or any(candidate.get(key) != value for key, value in expected.items())
        or candidate["model_config"] != source["model_config"]
        or candidate["profile"]["velocity_scale"] != source["profile"]["velocity_scale"]
    ):
        raise ValueError("Action-context candidate does not match the accepted V2 checkpoint")


def assess_action_context_migration(curriculum, actor, source, index, anchors, args, utilities):
    settings = curriculum.evaluation["development"]
    count = settings["episodes_per_seed_per_level"]
    cache = EvaluationCache(curriculum)
    development = score_split(
        cache, actor, index, anchors, settings["seeds"], settings, utilities.previous_ok
    )
    result = {"source": "action_context_migration", "development": development}
    confirmation_anchors = {}
    print(f"MIGRATION development passed={development['passed']}", flush=True)
    if development["passed"]:
        original = curriculum.new_policy(args.seed, action_context=False)
        original.load_state_dict(source["model"])
        confirmation_anchors = {
            prior: curriculum.score(original, prior, args.confirmation_seeds, count)[0]
            for prior in anchors
        }
        confirmation = score_split(
            cache, actor, index, confirmation_anchors, args.confirmation_seeds,
            settings, utilities.previous_ok,
        )
        result["confirmation"] = confirmation
        print(f"MIGRATION confirmation passed={confirmation['passed']}", flush=True)
    return result, confirmation_anchors, cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    entry = parser.add_mutually_exclusive_group()
    entry.add_argument("--entry-report", type=Path)
    entry.add_argument("--action-context-candidate", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--confirmation-seeds", type=int, nargs="+")
    parser.add_argument("--fit-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rollout-episodes", type=int, default=160)
    parser.add_argument("--fit-batch-size", type=int, default=8192)
    parser.add_argument("--fit-updates-per-round", type=int, default=64)
    parser.add_argument("--check-every", type=int, default=4)
    args = parser.parse_args()
    if args.rollout_episodes < 4 or min(args.fit_batch_size, args.fit_updates_per_round, args.check_every) < 1:
        parser.error("Rollout episodes must be at least 4 and update settings must be positive")
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    args.repo = REPO

    import torch

    torch.set_num_threads(1)
    with TemporaryDirectory(prefix="cooperative-v2-continue-") as directory:
        runner = prepare_runner(Path(directory))
        sys.path.insert(0, str(runner.parent))
        import cooperative_curriculum as utilities

        progress = read_json(args.run_dir / "progress.json")
        args.seed = progress["seed"]
        checkpoint_path = args.run_dir / "last_accepted.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        config_sha = digest(args.config)
        if (
            checkpoint.get("schema") != "cooperative-flight-course-checkpoint-v1"
            or checkpoint.get("config_sha256") != config_sha
            or checkpoint.get("training_seed") != args.seed
            or checkpoint.get("accepted_level_count") != progress["accepted_level_count"]
        ):
            raise ValueError("Checkpoint, curriculum and progress do not describe the same accepted run")
        candidate = (
            torch.load(args.action_context_candidate, map_location="cpu", weights_only=True)
            if args.action_context_candidate else None
        )
        args.action_context = bool(checkpoint.get("action_context", False)) or candidate is not None
        if args.confirmation_seeds is None:
            if candidate is not None:
                args.confirmation_seeds = candidate["config"]["confirmation_seeds"]
            elif args.action_context and (args.run_dir / "launch.json").is_file():
                args.confirmation_seeds = read_json(args.run_dir / "launch.json")["confirmation_seeds"]
            else:
                args.confirmation_seeds = [319501, 319502]
        curriculum = utilities.Curriculum(args)
        start, baselines = accepted_anchors(curriculum, progress)
        dev = curriculum.evaluation["development"]
        holdout = curriculum.evaluation["independent_holdout"]
        occupied = set(dev["seeds"] + holdout["seeds"] + curriculum.train["training_seeds"])
        if (
            len(set(args.confirmation_seeds)) != len(args.confirmation_seeds)
            or len(args.confirmation_seeds) != len(dev["seeds"])
            or occupied.intersection(args.confirmation_seeds)
        ):
            raise ValueError("Confirmation must use the same number of distinct unused seeds")
        identity = {
            "training_seed": args.seed, "checkpoint_sha256": digest(checkpoint_path),
            "curriculum_sha256": config_sha, "accepted_level_count": start,
            "blocked_level": progress["blocked_level"],
        }
        saved = read_json(args.entry_report) if args.entry_report else None
        if saved is not None:
            check_saved_report(
                saved, identity, baselines, curriculum.levels, dev,
                args.confirmation_seeds, utilities.previous_ok,
            )
        if candidate is not None:
            check_action_context_candidate(candidate, checkpoint, identity, progress["blocked_level"])
        actor = curriculum.new_policy(args.seed)
        actor.load_state_dict((candidate if candidate is not None else checkpoint)["model"])
        args.out.mkdir(parents=True)
        (args.out / "curriculum.yaml").write_bytes(args.config.read_bytes())
        write_json(args.out / "launch.json", {
            **identity,
            "action_context": args.action_context,
            "confirmation_seeds": args.confirmation_seeds,
            "fit_device": args.fit_device,
            "rollout_episodes": args.rollout_episodes,
            "fit_batch_size": args.fit_batch_size,
            "fit_updates_per_round": args.fit_updates_per_round,
            "check_every": args.check_every,
        })
        confirmation_baselines, cache = None, None
        if candidate is not None:
            saved, confirmation_baselines, cache = assess_action_context_migration(
                curriculum, actor, checkpoint, start, baselines, args, utilities
            )
            write_json(args.out / "migration.json", {
                **identity, "candidate_sha256": digest(args.action_context_candidate),
                "passed": passed(saved), **saved,
            })
            if not passed(saved):
                raise SystemExit("Action-context candidate failed migration; see migration.json")
        if continue_levels(
            curriculum, actor, progress, start, args, utilities, saved,
            initial_confirmation_baselines=confirmation_baselines, initial_cache=cache,
        ):
            progress["status"] = "independent_holdout"
            write_json(args.out / "progress.json", progress)
            certified = utilities.independent(curriculum, actor, args.seed, args.out)
            write_pd_comparison(args.out, holdout, curriculum.levels, args.seed, certified)
            progress.update(status="completed", certified=certified)
            write_json(args.out / "progress.json", progress)
        print(f"status={progress['status']} accepted_levels={progress['accepted_level_count']}", flush=True)


if __name__ == "__main__":
    main()
