"""Run optional CPU diagnostics and disturbance training for scheduled routes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from math import isfinite
from pathlib import Path
import subprocess
import sys
from time import monotonic, sleep

from continue_cooperative_v2 import read_json, write_json
from run_cooperative_speed_transfer import (
    DISTURBED_ARM,
    load_supplement,
    supplemental_cases,
)
from run_cooperative_v2 import REPO


ENTRY = REPO / "scripts/run_cooperative_speed_transfer.py"
SEEDS = (71, 171, 271)


def weights(directory, arms, seeds):
    return [
        directory / f"{arm}_{seed}" / "candidate.pt" for arm in arms for seed in seeds
    ]


def wait_for_weights(paths, minutes):
    deadline = monotonic() + minutes * 60
    while True:
        missing = [path for path in paths if not path.is_file()]
        if not missing:
            return
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise SystemExit("Missing checkpoint(s): " + ", ".join(map(str, missing)))
        print(
            f"Waiting for {len(missing)} checkpoint(s), including {missing[0]}",
            flush=True,
        )
        sleep(min(remaining, 30))


def run_logged(command, log):
    print(f"Starting {log.stem} | {log}", flush=True)
    with log.open("w", encoding="utf-8") as output:
        result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT)
    return result.returncode


def summary(cases, output):
    result, factorial = {}, {}
    for group, case in cases:
        outcome = read_json(output / group / case["id"] / "comparison.json")[case["id"]]
        result[case["id"]] = {
            method: data["metrics"] for method, data in outcome.items()
        }
        if group == "wind_delay":
            speed = str(case["speed_band_mps"][0])
            factorial.setdefault(speed, {})[case["factor"]] = result[case["id"]]

    contrasts = {}
    for speed, cells in factorial.items():
        if cells.keys() != {"clean", "wind", "delay", "both"}:
            continue
        contrasts[speed] = {}
        for method in cells["clean"]:
            contrasts[speed][method] = {}
            for metric in ("successes", "median_path_error_p95_m"):
                clean, wind, delay, both = (
                    cells[name][method][metric]
                    for name in ("clean", "wind", "delay", "both")
                )
                contrasts[speed][method][metric] = {
                    "wind_only_minus_clean": wind - clean,
                    "delay_only_minus_clean": delay - clean,
                    "wind_delay_interaction": both - wind - delay + clean,
                }
    write_json(
        output / "summary.json", {"cases": result, "factorial_contrasts": contrasts}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--route",
        choices=("all", "wind-delay", "endurance", "disturbed"),
        default="all",
    )
    parser.add_argument("--case", help="Run just one case within this route")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--wait-minutes", type=float, default=0)
    parser.add_argument("--fit-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    if not args.source.is_file():
        parser.error(f"Source checkpoint missing: {args.source}")
    if args.workers < 1 or not isfinite(args.wait_minutes) or args.wait_minutes < 0:
        parser.error("Workers must be positive and wait time must be nonnegative")
    if len(set(args.seeds)) != len(args.seeds) or not set(args.seeds) <= set(SEEDS):
        parser.error(f"Select distinct training seeds from {SEEDS}")

    plan = load_supplement()
    training = args.route == "disturbed"
    groups = {
        "all": ("wind_delay", "endurance"),
        "wind-delay": ("wind_delay",),
        "endurance": ("endurance",),
        "disturbed": ("wind_delay",),
    }[args.route]
    cases = [
        (group, case)
        for group in groups
        for case in supplemental_cases(plan, group)
        if args.case is None or case["id"] == args.case
    ]
    if training and args.case is None:
        cases.append(("retention", {"id": "anchor_175"}))
    if not cases:
        parser.error("No matching case for this route")

    control_arms = (
        ("joint_residual",) if training else ("joint_residual", "joint_full_adapted")
    )
    control = weights(args.checkpoints, control_arms, args.seeds)
    if not args.wait_minutes:
        wait_for_weights(control, 0)
    args.out.mkdir(parents=True, exist_ok=False)
    logs = args.out / "logs"
    logs.mkdir()
    base = [sys.executable, "-u", str(ENTRY), "--source", str(args.source.resolve())]
    trained = []
    if training:
        fit_out = args.out / "trained"
        fit_out.mkdir()
        for seed, target in zip(
            args.seeds, weights(fit_out, (DISTURBED_ARM,), args.seeds)
        ):
            log = logs / f"train_{seed}.log"
            command = [
                *base,
                "train",
                "--arm",
                DISTURBED_ARM,
                "--seed",
                str(seed),
                "--fit-device",
                args.fit_device,
                "--out",
                str(target.parent),
            ]
            if run_logged(command, log):
                raise SystemExit(f"Training failed. See {log}")
            trained.append(target)
    wait_for_weights(control, args.wait_minutes)

    jobs = []
    for group, case in cases:
        name = case["id"]
        command = [*base, "evaluate", "--case", name, "--compensated-pd"]
        if group == "retention":
            command.extend(["--eval-seeds", *map(str, plan["evaluation_seeds"])])
        else:
            command.extend(["--scenario-group", group])
        command.extend(
            [
                "--out",
                str(args.out / group / name),
                "--checkpoints",
                *map(str, control + trained),
            ]
        )
        jobs.append((command, logs / f"{name}.log"))
    write_json(
        args.out / "launch.json",
        {"route": args.route, "cases": cases, "jobs": [cmd for cmd, _ in jobs]},
    )
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        runs = [(executor.submit(run_logged, cmd, log), log) for cmd, log in jobs]
        failures = [str(log) for task, log in runs if task.result() != 0]
    if failures:
        raise SystemExit("Some evaluations failed. See " + ", ".join(failures))
    summary(cases, args.out)
    print(
        f"Completed {len(cases)} evaluations | {args.out / 'summary.json'}", flush=True
    )


if __name__ == "__main__":
    main()
