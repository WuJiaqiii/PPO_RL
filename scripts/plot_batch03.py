"""Plot stored trajectories and paired evaluation metrics."""

import argparse, csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    a = p.parse_args()
    root = a.root
    if (root / "video.csv").exists():
        rows = read(root / "video.csv")
        fig, axes = plt.subplots(2, 1, figsize=(9, 6), layout="constrained")
        for ax, key in zip(axes, ["visible", "jitter"]):
            for method in ["fixed", "direct", "offline", "learned_offline"]:
                ax.plot(
                    range(4),
                    [
                        np.mean(
                            [
                                float(r[key])
                                for r in rows
                                if r["method"] == method and int(r["case"]) == i
                            ]
                        )
                        for i in range(4)
                    ],
                    "o-",
                    label=method,
                )
            ax.set_xticks(range(4), ["V0", "V1", "V2", "V3"])
            ax.set_ylabel(key)
        axes[0].legend()
        fig.savefig(root / "video.png")
        return
    rows = read(root / "summary.csv")
    fig, axes = plt.subplots(
        1, 3, figsize=(14, max(4, len(rows) / 5)), layout="constrained"
    )
    for ax, case in zip(axes, ["0", "3", "8"]):
        sub = [r for r in rows if r["case"] == case]
        left = np.zeros(len(sub))
        for key, color in zip(
            ["stable", "unsettled", "failed"], ["#298478", "#edb43b", "#bf4852"]
        ):
            v = np.array([float(r[key]) for r in sub]) * 100
            ax.barh(range(len(sub)), v, left=left, color=color, label=key)
            left += v
        ax.set_yticks(
            range(len(sub)), [r["method"] for r in sub] if case == "0" else []
        )
        ax.set(xlim=(0, 100), title="A" + case, xlabel="Episodes (%)")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncols=3)
    fig.savefig(root / "outcomes.png", dpi=150)
    plt.close(fig)
    rows = read(root / "by_seed.csv")
    for name in sorted(set(r["method"] for r in rows)):
        subset = [r for r in rows if r["method"] == name and r["case"] == "8"]
        traces = [
            r[key] for r in subset for key in ("typical_trace", "worst_trace") if r[key]
        ]
        fig = plt.figure(figsize=(11, 5), layout="constrained")
        ax = fig.add_subplot(121, projection="3d")
        curve = fig.add_subplot(122)
        for file in dict.fromkeys(traces):
            with np.load(root / file) as f:
                x = f["state"][:, :3]
            label = file.split("_")[1] + " / " + file[-8:-4]
            ax.plot(*x.T)
            curve.plot(
                np.arange(1, len(x) + 1) * 0.02, np.linalg.norm(x, axis=1), label=label
            )
        ax.invert_zaxis()
        ax.set(xlabel="North (m)", ylabel="East (m)", zlabel="Down (m)", title=name)
        curve.set(
            xlabel="Time (s)",
            ylabel="Position error (m)",
            title="A8 examples by seed / slot",
        )
        curve.legend()
        fig.savefig(root / (name + "_A8.png"), dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
