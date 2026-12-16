"""Plot audit summaries and first offline edit; does not need torch."""

import argparse, csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(root, suite):
    with (root / f"{suite}_summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), layout="constrained")
    specs = (
        [("stable", "Stable (%)", 100), ("final_m", "Final error (cm)", 100)]
        if suite == "A"
        else [
            ("visible", "Fully visible frames (%)", 100),
            ("center_rms", "Center RMS (% of crop)", 100),
        ]
    )
    methods = sorted(set(r["method"] for r in rows))
    for ax, (metric, label, scale) in zip(axes, specs):
        for j, name in enumerate(methods):
            subset = [r for r in rows if r["method"] == name]
            x = np.arange(len(subset))
            width = 0.8 / len(methods)
            ax.bar(
                x + width * (j - (len(methods) - 1) / 2),
                [float(r[metric + "_mean"]) * scale for r in subset],
                yerr=[float(r[metric + "_std"] or 0) * scale for r in subset],
                capsize=2,
                width=width,
                label=name,
            )
            ax.set_xticks(x, [r["case"] for r in subset])
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.2)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside upper center",
        ncols=min(4, len(methods)),
    )
    fig.savefig(root / f"{suite}.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    for s in "AB":
        if (root / f"{s}_summary.csv").exists():
            plot(root, s)
    for path in sorted(root.glob("B8_[0-9]*.csv"))[:1]:
        x = np.loadtxt(path, delimiter=",", skiprows=1)
        fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
        t = np.arange(len(x)) / 25
        ax.fill_between(
            t, x[:, 8] - 0.23, x[:, 8] + 0.23, alpha=0.18, label="Offline crop span"
        )
        ax.plot(t, x[:, 0], label="Box center")
        ax.plot(t, x[:, 8], label="Edited center", ls="--")
        ax.set(xlabel="Time (s)", ylabel="Normalized horizontal position", ylim=(0, 1))
        ax.legend(ncols=3)
        fig.savefig(root / "B8_example.png", dpi=160)
