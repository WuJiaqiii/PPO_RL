"""Compare three learning changes at the single-aircraft V2 5 m/s route."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from continue_cooperative_v2 import digest, read_json, write_json
from evaluate_cooperative_v2_entry import accepted_anchors, paired_comparison, passes_level
from run_cooperative_v2 import CONFIG, REPO, prepare_runner

METHODS = {"protected_replay", "action_context", "pd_residual_ppo"}


def settings_from(path, baseline):
    plan = read_json(path)
    method = plan.get("method")
    if (
        plan.get("schema") != "cooperative-v2-speed5-experiment-v1"
        or plan.get("level") != "speed_straight_05"
        or method not in METHODS
    ):
        raise ValueError("Expected one of the three configured 5 m/s experiments")
    if baseline and method == "pd_residual_ppo":
        raise ValueError("Use the nominal PD column as the zero-residual baseline")
    if method != "pd_residual_ppo":
        fit = plan["imitation"]
        if fit["rollout_episodes"] < 10 or min(
            fit["rounds"], fit["fit_batch_size"], fit["updates_per_round"]
        ) < 1:
            raise ValueError("Invalid imitation budget")
    else:
        ppo = plan["ppo"]
        positive = (
            "updates", "parallel_envs", "rollout_decisions", "minibatch_size",
            "epochs", "actor_lr", "critic_lr", "initial_std",
            "residual_limit_mps", "discount_time_s",
        )
        if any(ppo[name] <= 0 for name in positive) or not 0 <= ppo["gae_lambda"] <= 1:
            raise ValueError("Invalid PPO budget or settings")
    return plan


def widened_policy(model_type, model_config, incumbent, obs_dim, torch):
    widened = model_type(obs_dim + 3, obs_dim + 3, model_config, create_optimizers=False)
    weights = dict(incumbent.state_dict())
    for key in ("actor.0.weight", "critic.0.weight"):
        existing = weights[key]
        weights[key] = torch.cat((existing, existing.new_zeros((len(existing), 3))), dim=1)
    widened.load_state_dict(weights)
    return widened


def make_report(course, index, candidate, incumbent, dev_baselines, dev, confirmation, utilities):
    results = {}
    count = dev["episodes_per_seed_per_level"]
    for name, seeds in (("development", dev["seeds"]), ("confirmation", confirmation)):
        actor, actor_rows = course.score(candidate, index, seeds, count)
        start, _ = course.score(incumbent, index, seeds, count)
        pd, pd_rows = course.score(None, index, seeds, count)
        prior = {}
        for anchor, original in dev_baselines.items():
            baseline = original if name == "development" else course.score(incumbent, anchor, seeds, count)[0]
            after, _ = course.score(candidate, anchor, seeds, count)
            level_name = course.levels[anchor][1]["id"]
            row = {
                "baseline": baseline,
                "candidate": after,
                "passed": utilities.previous_ok(
                    after, baseline, dev, "max_extra_old_course_failures_per_64_episodes"
                ),
            }
            key = "median_path_error_p95_m"
            if key in baseline and key in after:
                row["p95_delta_m"] = after[key] - baseline[key]
            prior[level_name] = row
        results[name] = {
            "seeds": seeds,
            "candidate": actor,
            "incumbent": start,
            "pd": pd,
            "candidate_vs_pd": paired_comparison(actor_rows, pd_rows),
            "old_level_regressions": prior,
            "passes_course_gate": passes_level(actor, dev) and all(row["passed"] for row in prior.values()),
        }
        print(f"EVAL {name} candidate={actor['successes']}/{actor['episodes']} pd={pd['successes']}/{pd['episodes']}", flush=True)
    return results


def run(args, plan, utilities, torch, residual_module):
    source = args.run_dir / "last_accepted.pt"
    progress = read_json(args.run_dir / "progress.json")
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    config_sha = digest(args.config)
    identity = {
        "schema": "cooperative-flight-course-checkpoint-v1",
        "config_sha256": config_sha,
        "training_seed": progress["seed"],
        "accepted_level_count": progress["accepted_level_count"],
    }
    if any(checkpoint.get(key) != value for key, value in identity.items()):
        raise ValueError("Checkpoint, curriculum and progress do not match")
    method = "baseline" if args.baseline else plan["method"]
    is_residual = method == "pd_residual_ppo"
    uses_context = method == "action_context"
    if is_residual and args.fit_device != "cpu":
        raise ValueError("The residual PPO experiment uses CPU for rollouts and fitting")

    class StudyCurriculum(utilities.Curriculum):
        conditioned_actor = None

        def encode_observation(self, state, env):
            if not uses_context:
                return state
            scale = torch.as_tensor(
                getattr(env, "scale", self.profile["velocity_scale"]),
                dtype=state.dtype, device=state.device,
            )
            base_scale = state.new_tensor(self.profile["velocity_scale"])
            context = (scale / base_scale).log2().expand(len(state), 3)
            return torch.cat((state, context), dim=1)

        def policy_action(self, actor, env):
            if isinstance(actor, residual_module.ResidualPolicy):
                return actor.action(env)
            if actor is self.conditioned_actor and actor is not None:
                return super().policy_action(actor, env)
            return env.teacher() if actor is None else actor.predict_tensor(env.observation)

    fit = plan.get("imitation", {})
    context = SimpleNamespace(
        repo=REPO, config=args.config, reference=args.reference, fit_device=args.fit_device,
        rollout_episodes=fit.get("rollout_episodes"), fit_batch_size=fit.get("fit_batch_size"),
        fit_updates_per_round=fit.get("updates_per_round"),
    )
    # Residual rollouts and smoke checks only need course geometry and saved model parameters.
    saved_profile = checkpoint if is_residual or args.smoke else None
    course = StudyCurriculum(context, evaluation_checkpoint=saved_profile)
    index, dev_baselines = accepted_anchors(course, progress)
    if course.levels[index][1]["id"] != plan["level"]:
        raise ValueError("This comparison starts from the checkpoint immediately before speed_straight_05")
    named = {level["id"]: number for number, (_, level) in enumerate(course.levels)}
    protected = named[plan["protected_level"]] if method == "protected_replay" else None
    if protected is not None and protected not in dev_baselines:
        raise ValueError("The protected level must be an accepted regression anchor")
    dev = course.evaluation["development"]
    confirmation = plan["confirmation_seeds"]
    occupied = set(dev["seeds"] + course.evaluation["independent_holdout"]["seeds"] + course.train["training_seeds"])
    if len(set(confirmation)) != len(dev["seeds"]) or len(confirmation) != len(dev["seeds"]) or occupied.intersection(confirmation):
        raise ValueError("The confirmation split must have the required number of distinct unused seeds")
    seed = progress["seed"]
    start_seed = plan["rollout_seed"] + seed * 10000
    incumbent = course.new_policy(seed)
    incumbent.load_state_dict(checkpoint["model"])
    if is_residual:
        candidate = residual_module.ResidualPolicy(course, plan["ppo"], checkpoint["observation_dim"])
    elif uses_context:
        candidate = widened_policy(
            utilities.fixed.AsymmetricPPO, course.model_config, incumbent,
            checkpoint["observation_dim"], torch,
        )
        course.conditioned_actor = candidate
    else:
        candidate = course.new_policy(seed)
        candidate.load_state_dict(checkpoint["model"])

    args.out.mkdir(parents=True, exist_ok=False)
    manifest = {
        "method": method, "level": plan["level"], "training_seed": seed,
        "checkpoint_sha256": digest(source), "curriculum_sha256": config_sha,
        "fit_device": args.fit_device, "smoke": args.smoke, "config": plan,
    }
    writes = []
    write_json(args.out / "launch.json", manifest)

    def emit(stats):
        writes.append(stats)
        write_json(args.out / "training.json", writes)
        print(stats, flush=True)

    if is_residual:
        residual_module.train_residual(course, candidate, index, start_seed, plan["ppo"], emit, smoke=args.smoke)
    elif args.smoke:
        current_x, current_y = course.collect(index, 4, start_seed, max_steps=12)
        prior_x, prior_y = course.collect(min(dev_baselines), 4, start_seed, max_steps=12)
        x = torch.cat((current_x, prior_x))
        y = torch.cat((current_y, prior_y))
        if uses_context:
            with torch.no_grad():
                torch.testing.assert_close(candidate.predict_tensor(x), incumbent.predict_tensor(x[:, :-3]))
        emit(course.fit_student(candidate, x, y, 1))
    else:
        for round_number in range(fit["rounds"]):
            emit(course.round(
                candidate, index, round_number, start_seed + round_number,
                previous_anchor_indices=tuple(dev_baselines), protected_replay_index=protected,
            ))

    model = candidate.model if is_residual else candidate
    utilities.fixed.archive(args.out / "candidate.pt", {
        **manifest, "schema": "cooperative-v2-experiment-candidate-v1",
        "model": model.state_dict(), "model_config": model.config,
        "profile": course.profile,
        "observation_dim": checkpoint["observation_dim"] + (3 if uses_context else 0),
    })
    if not args.smoke:
        results = make_report(course, index, candidate, incumbent, dev_baselines, dev, confirmation, utilities)
        write_json(args.out / "comparison.json", {
            **manifest, **results,
            "passes_both_gates": all(result["passes_course_gate"] for result in results.values()),
        })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--fit-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    plan = settings_from(args.experiment, args.baseline)

    import torch

    torch.set_num_threads(1)
    sys.path.insert(0, str(REPO))
    import cooperative_residual_ppo

    with TemporaryDirectory(prefix="cooperative-ablation-") as directory:
        runner = prepare_runner(Path(directory))
        sys.path.insert(0, str(runner.parent))
        import cooperative_curriculum as utilities

        run(args, plan, utilities, torch, cooperative_residual_ppo)


if __name__ == "__main__":
    main()
