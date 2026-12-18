"""Re-score the sampled F4/F5 trajectories in a Batch07 results archive."""

import argparse, csv, io, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from scripts.b08_metrics import sweep


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot(d, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(11, 4.5), layout="constrained")
    ax = fig.add_subplot(121, projection="3d")
    for prefix, label in [("ref_", "Desired camera path"), ("", "Camera path")]:
        ax.plot(*[d[prefix + i] for i in "xyz"], label=label)
    ax.set(xlabel="X (m)", ylabel="Y (m)", zlabel="Z (m)")
    ax.legend(fontsize=8)
    ax = fig.add_subplot(122)
    t = np.arange(1, len(d) + 1) / 50
    ax.plot(t, distance(d) * 100, lw=1.4)
    ax.axhline(30, color="tomato", ls="--")
    ax.axvspan(0, 5, color="gray", alpha=0.15)
    ax.set(xlabel="Time (s)", ylabel="Position error (cm)", title=path.stem)
    fig.savefig(path, dpi=145)
    plt.close(fig)


def distance(d):
    return np.sqrt(sum((d[i] - d["ref_" + i]) ** 2 for i in "xyz"))


def audit(src, out, plots):
    rows = []
    groups = defaultdict(list)
    with zipfile.ZipFile(src) as z:
        for name in sorted(z.namelist()):
            path = Path(name)
            if (
                "__MACOSX" in name
                or path.parent.parent.name != "b07_follow"
                or not path.name.startswith(("F4_", "F5_"))
                or path.suffix != ".csv"
            ):
                continue
            arm, seed = path.parent.name.split("_")
            case, test = path.stem.split("_")
            d = np.atleast_1d(
                np.genfromtxt(io.BytesIO(z.read(name)), names=True, delimiter=",")
            )
            if not 0 < len(d) <= 1500 or (len(d) < 1500 and not d["terminated"][-1]):
                raise ValueError(name)
            # Archived traces stop on first exit. Pad missing time as failed.
            x = np.zeros((1500, 1))
            centered = np.zeros_like(x, dtype=bool)
            dead = np.ones_like(centered)
            x[: len(d), 0] = distance(d)
            centered[: len(d), 0] = np.hypot(d["cx"] - 0.5, d["cy"] - 0.5) < 0.1
            dead[: len(d), 0] = d["terminated"]
            for r in sweep(x, centered, dead):
                rows.append(dict(arm=arm, case=case, seed=seed, test=test, **r))
                groups[arm, case, r["cm"], r["pct"]].append(r)
            if plots and seed == "701" and test == "117001":
                plot(d, out / f"{arm}_{case}_{seed}_{test}.png")
    if not rows:
        raise ValueError("No Batch07 follow traces")
    write(out / "sampled_traces.csv", rows)
    write(
        out / "sampled_summary.csv",
        [
            dict(
                arm=a,
                case=c,
                cm=cm,
                pct=pct,
                traces=len(v),
                **{
                    k: np.mean([r[k] for r in v])
                    for k in ("score", "success", "longest_bad_s")
                },
            )
            for (a, c, cm, pct), v in groups.items()
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plots", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    audit(a.archive, a.out, a.plots)
