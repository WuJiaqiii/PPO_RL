"""Compare identical trial keys; never pool best and last or incomplete pairings."""

import argparse, csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
from .evaluate import write


def rows(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root
    groups = defaultdict(dict)

    def add(key, index, row, success):
        if index in groups[key]:
            raise ValueError(f"Duplicate key {key} {index}")
        groups[key][index] = (
            float(row[success]),
            float(row["rmse_m"]) if row["rmse_m"] else None,
        )

    for f in root.glob("seed_*/*/heldout.csv"):
        for r in rows(f):
            add(
                ("heldout", r["seed"], r["checkpoint"], r["arm"]),
                (r["course"],),
                r,
                "success",
            )
    for f in root.glob("bench/*/seed_*/*/*/summary.csv"):
        mode, seed, arm, ck = f.relative_to(root).parts[1:5]
        key = (mode, seed.removeprefix("seed_"), ck, arm)
        if mode == "near":
            for path in f.parent.glob("model0/*/*/episodes.csv"):
                for r in rows(path):
                    add(
                        key,
                        (path.parent.parent.name, path.parent.name, r["slot"]),
                        r,
                        "pass30",
                    )
        else:
            for r in rows(f.parent / "episodes.csv"):
                add(key, (r["seed"], r["route"], r["profile"], r["slot"]), r, "success")
    out = []
    for (mode, seed, ck, arm), trial in sorted(groups.items()):
        for baseline in ("frozen", "ppo"):
            other = groups.get((mode, seed, ck, baseline))
            if arm == baseline or not other:
                continue
            if trial.keys() != other.keys():
                raise ValueError(f"Unmatched trials {mode} {seed} {arm} vs {baseline}")
            diff = [
                v[1] - other[i][1]
                for i, v in trial.items()
                if v[1] is not None and other[i][1] is not None
            ]
            out.append(
                dict(
                    mode=mode,
                    seed=seed,
                    checkpoint=ck,
                    arm=arm,
                    baseline=baseline,
                    n=len(trial),
                    n_rmse=len(diff),
                    delta_success_pp=100
                    * mean(v[0] - other[i][0] for i, v in trial.items()),
                    delta_rmse_m=mean(diff) if diff else None,
                    lower_rmse=sum(x < 0 for x in diff),
                )
            )
    if not out:
        parser.error("Run baselines and at least one paired evaluation first")
    write(root / "paired.csv", out)
    print(root / "paired.csv")


if __name__ == "__main__":
    main()
