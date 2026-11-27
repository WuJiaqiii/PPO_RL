#!/usr/bin/env python3
"""Validate the simulation curriculum design and print its training budget."""

import argparse
import math
from pathlib import Path

import yaml


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bounds(value, label, *, minimum=0.0, maximum=math.inf):
    require(
        isinstance(value, list)
        and len(value) == 2
        and all(type(limit) in (int, float) and math.isfinite(limit) for limit in value)
        and minimum <= value[0] <= value[1] <= maximum,
        f"{label} must be an ordered interval within [{minimum}, {maximum}]",
    )
    return value


def check_fractions(weights, label):
    require(
        isinstance(weights, dict)
        and all(
            type(weight) in (int, float) and 0 < weight <= 1
            for weight in weights.values()
        )
        and math.isclose(sum(weights.values()), 1.0, abs_tol=1e-9),
        f"{label} must contain positive fractions that sum to 1",
    )


def check_scenario(task, scenario, design, label):
    require(scenario["deadline_s"] > 0, f"{label}: deadline must be positive")
    if task == "hover":
        bounds(
            scenario["initial_position_error_m"], f"{label}.initial_position_error_m"
        )
        bounds(scenario["initial_speed_mps"], f"{label}.initial_speed_mps")
        require(
            0 < scenario["dwell_s"] <= scenario["deadline_s"],
            f"{label}: invalid dwell time",
        )
        return
    if task == "route":
        require(bool(scenario["shape"]), f"{label}: route shape is missing")
        speed_cap = design["policy"]["horizontal_speed_norm_limit_mps"]
        bounds(
            scenario["reference_speed_mps"],
            f"{label}.reference_speed_mps",
            minimum=0.01,
            maximum=speed_cap,
        )
        return

    settings = design["simulation"]
    limits = design["policy"]
    interior = settings["arena_half_width_m"] - settings["start_boundary_margin_m"]
    speed_cap = limits["target_speed_norm_limit_mps"]
    fastest_target = bounds(
        scenario["target_initial_speed_mps"],
        f"{label}.target_initial_speed_mps",
        maximum=speed_cap,
    )[1]
    radius = scenario["capture_radius_m"]
    require(radius > 0, f"{label}: radius must be positive")
    fits = interior - scenario["target_start_half_width_m"]
    distance = bounds(
        scenario["initial_distance_m"],
        f"{label}.initial_distance_m",
        minimum=radius + 0.001,
        maximum=fits,
    )[1]
    bounds(
        scenario["target_start_altitude_m"],
        f"{label}.target_start_altitude_m",
        minimum=settings["flight_altitude_m"][0],
        maximum=settings["flight_altitude_m"][1],
    )
    require(
        bool(scenario["target_modes"])
        and set(scenario["target_modes"]) <= {"straight", "singer", "dubins", "hybrid"}
        and bool(scenario["geometry"])
        and set(scenario["geometry"])
        <= {"random", "overtaking", "head_on", "crossing"},
        f"{label}: unknown target motion or initial geometry",
    )
    if "overtaking" in scenario["geometry"]:
        ideal_gap_closure = (
            limits["horizontal_speed_norm_limit_mps"] - fastest_target
        ) * scenario["deadline_s"]
        require(
            ideal_gap_closure > distance - radius,
            f"{label}: deadline cannot cover the ideal same-direction case",
        )


def check_levels(stage, design):
    stage_id, task = stage["id"], stage["task"]
    levels = {}
    base = {**design["tasks"][task], **stage["scenario"]}
    for level in stage["levels"]:
        level_id = level["id"]
        require(level_id not in levels, f"stage {stage_id}: duplicate level {level_id}")
        require(
            level["overrides"].keys() <= base.keys(),
            f"stage {stage_id}/{level_id}: unknown override",
        )
        levels[level_id] = {**base, **level["overrides"]}
        check_scenario(task, levels[level_id], design, f"stage {stage_id}/{level_id}")
    require(bool(levels), f"stage {stage_id}: no levels")
    case_ids = set()
    for case in stage.get("validate", {}).get("cases", []):
        case_id, level = case["id"], case["level"]
        require(
            case_id not in case_ids and level in levels,
            f"stage {stage_id}: invalid case {case_id}",
        )
        case_ids.add(case_id)
        for field, value in case["fixed"].items():
            allowed = levels[level].get(field)
            require(
                isinstance(allowed, list),
                f"stage {stage_id}/{case_id}: unknown or fixed field {field}",
            )
            within_level = (
                allowed[0] <= value <= allowed[1]
                if type(value) in (int, float)
                else value in allowed
            )
            require(
                within_level,
                f"stage {stage_id}/{case_id}: {field} is outside its level",
            )
    return max(level["deadline_s"] for level in levels.values())


def validate_design(design):
    require(design["schema"] == "flight-curriculum-design-v1", "unknown design schema")
    sim, policy, ppo = (design[key] for key in ("simulation", "policy", "ppo"))
    ticks_per_decision = sim["policy_step_s"] / sim["physics_step_s"]
    require(
        ticks_per_decision >= 1 and ticks_per_decision.is_integer(),
        "policy period must span whole physics ticks",
    )
    require(
        0
        < policy["target_speed_norm_limit_mps"]
        < policy["horizontal_speed_norm_limit_mps"],
        "target speed must be below the aircraft's horizontal limit",
    )
    require(
        0 < sim["start_boundary_margin_m"] < sim["arena_half_width_m"],
        "initial margin must fit the arena",
    )
    check_fractions(
        design["progression"]["replay_physics_step_fractions"], "replay shares"
    )
    sampling_share = design["progression"]["current_stage_prior_levels_fraction"]
    require(0 <= sampling_share < 1, "prior level fraction must be in [0, 1)")

    validation = design["validation"]
    seeds = [
        *validation["training_seeds"],
        *validation["level_seed_sets"],
        validation["regression_seed"],
        *validation["holdout_seeds"],
    ]
    require(
        len(seeds) == len(set(seeds)),
        "training, validation, regression and holdout seeds must be distinct",
    )
    stages = design["stages"]
    ids = [stage["id"] for stage in stages]
    require(
        bool(ids) and ids == [f"{i:02}" for i in range(1, len(ids) + 1)],
        "stage IDs must be consecutive",
    )
    require(
        set(design["progression"]["replay_anchor_stages"]) <= set(ids[:-1]),
        "replay references must name earlier stages",
    )
    rollout_s = ppo["rollout_decisions"] * sim["policy_step_s"]
    steps_per_update = (
        ppo["rollout_decisions"] * ppo["parallel_envs"] * int(ticks_per_decision)
    )
    level_count = 0
    for stage in stages:
        stage_id, task, updates = stage["id"], stage["task"], stage["max_updates"]
        require(
            type(updates) is int and updates > 0,
            f"stage {stage_id}: invalid update budget",
        )
        if task == "mixed":
            shares = stage["physics_step_fractions"]
            check_fractions(shares, f"stage {stage_id} mix")
            require(
                stage_id == ids[-1] and shares.keys() <= set(ids[:-1]),
                "the final mix must refer to earlier stages",
            )
            continue
        level_count += len(stage["levels"])
        deadline = check_levels(stage, design)
        require(
            updates * rollout_s >= deadline,
            f"stage {stage_id}: budget cannot span one full episode deadline per environment",
        )
        require(
            0 < stage["gate"]["min_success_rate"] <= 1,
            f"stage {stage_id}: invalid success threshold",
        )
    return (
        len(stages),
        level_count,
        steps_per_update,
        sum(stage["max_updates"] for stage in stages),
    )


def main():
    default_path = (
        Path(__file__).resolve().parents[1] / "configs/flight_curriculum.yaml"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=default_path)
    args = parser.parse_args()
    try:
        design = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        stages, levels, steps_per_update, max_updates = validate_design(design)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.error(f"invalid curriculum design: {error}")
    print(f"Validated {stages} stages and {levels} difficulty levels")
    print(f"{steps_per_update:,} scheduled physics steps per full PPO update")
    print(
        f"Up to {max_updates:,} updates and {steps_per_update * max_updates:,} scheduled physics steps per training seed"
    )


if __name__ == "__main__":
    main()
