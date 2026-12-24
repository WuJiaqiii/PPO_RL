"""Configuration loading and validation for the fixed-wing capture benchmark."""

from pathlib import Path

import yaml

from .fixedwing_motion import FAMILIES
from .schedule import plan


class Loader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        obj = super().construct_mapping(node, deep)
        if len(obj) != len(node.value) or any(type(k) != str for k in obj):
            raise ValueError("Duplicate or non-string YAML key")
        return obj


def integer(x):
    return type(x) == int and x > 0


def settings(config):
    c = yaml.load(Path(config).read_text(encoding="utf-8"), Loader=Loader)
    a = c["control"]
    families = c["campaign"]["families"] + c["campaign"]["unseen"]
    if not (
        c["campaign"]["families"]
        and len(set(families)) == len(families)
        and set(families) <= set(FAMILIES)
    ):
        raise ValueError("unique known fixed-wing target families required")
    if not (
        0 < a["reference_mps"] < c["world"]["speed_limit"]
        and 0 < a["tilt_ref_deg"] <= a["loaded_ref_deg"] <= a["loaded_deg"] < 80
        and all(len(x) == 2 and 0 <= x[0] < x[1] for x in (a["fade_m"], a["drag_band"]))
        and len(a["residual_bound"]) == 4
        and all(v > 0 for v in a["residual_bound"])
        and all(
            a[k] > 0
            for k in (
                "filter_tau", "accel_tau", "accel_limit", "disturbance_tau",
                "difference_cap", "estimate_slew_mps2",
            )
        )
    ):
        raise ValueError("invalid capture controller parameters")
    cap = c.get("capture", {})
    if not (
        c.get("task") == "capture"
        and c.get("motion_profile") == "fixedwing"
        and 0 < float(cap.get("radius_m", 0)) <= 5
        and c.get("airframe", {}).get("airlib_fixedwing", False)
    ):
        raise ValueError("fixed-wing capture requires capture/radius, fixedwing profile and airlib_fixedwing")
    if not all(integer(v) for v in (c["width"], c["ppo"]["epochs"], c["ppo"]["batch"])):
        raise ValueError("invalid PPO dimensions")
    p = c["long_range"]
    fit = p["fit"]
    world = c["world"]
    cam = world["camera"]
    if not fit["stages"] or not all(
        integer(i)
        for i in [
            p["samples"], p["acquire_s"], p["confirm_s"], p["progress_s"],
            p["fixed_s"], p["warmup_s"], p["shift_s"], *p["windows_s"],
            fit["chunk_s"], fit["chunks"], fit["samples"],
            fit["validation_samples"], fit["seed"],
            *[s["rounds"] for s in fit["stages"]],
        ]
    ):
        raise ValueError("positive sample counts and durations required")
    if (
        not p["windows_s"]
        or sorted(set(p["windows_s"])) != p["windows_s"]
        or not p["warmup_s"] < p["fixed_s"] <= p["windows_s"][0]
        or not p["confirm_s"] <= p["acquire_s"]
        or p["acquire_s"] + p["windows_s"][-1] > 540
        or p["shift_s"] > p["windows_s"][0] // 2
        or fit["chunks"] * fit["chunk_s"] > 540
    ):
        raise ValueError("invalid acquisition, hold or shift timing")
    seeds = (
        p["seeds"]
        + [fit["validation_seed"]]
        + [fit["seed"] * 10000 + i + 1 for i in range(len(plan(fit)))]
    )
    if (
        not p["seeds"]
        or len(seeds) != len(set(seeds))
        or not all(map(integer, seeds))
    ):
        raise ValueError("independent train/selection/test seeds required")
    if not (
        0 < p["ideal_min_px"] <= cam["min_px"]
        and world["max_error"] <= p["ideal_max_error"] <= 500
    ):
        raise ValueError("invalid ideal envelope")
    for profile, depths in [
        ("native", p["native"]),
        ("ideal", p["ideal"]),
        ("ideal", fit["validation_depths"]),
    ] + [("ideal", s["depths"]) for s in fit["stages"]]:
        pixels = cam["min_px"] if profile == "native" else p["ideal_min_px"]
        error = world["max_error"] if profile == "native" else p["ideal_max_error"]
        maximum = min(
            260.0, error + c["gap"], cam["focal_px"] * cam["target_m"] / pixels
        )
        if (
            not depths
            or len(set(depths)) != len(depths)
            or any(not 5 <= d <= maximum for d in depths)
        ):
            raise ValueError(
                f"{profile} depths must be distinct and within [5,{maximum:g}] m"
            )
    return c
