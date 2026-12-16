"""Render the precision and editing experiments from saved tables."""

import argparse, csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(root, name, group, fields):
    if not (root / name).exists():
        return
    with (root / name).open() as f:
        rows = list(csv.DictReader(f))
    cases = sorted(set(int(r["case"]) for r in rows))
    groups = list(dict.fromkeys(r[group] for r in rows))
    fig, axes = plt.subplots(
        len(fields),
        1,
        figsize=(max(10, len(cases)), max(7, len(groups) * 0.9 + 2)),
        layout="constrained",
    )
    for ax, (key, title, scale) in zip(axes, fields):
        vals = np.array(
            [
                [
                    float(
                        next(
                            r[key]
                            for r in rows
                            if r[group] == g and int(r["case"]) == i
                        )
                    )
                    * scale
                    for i in cases
                ]
                for g in groups
            ]
        )
        ax.imshow(
            vals, aspect="auto", cmap="Blues", vmin=0, vmax=max(0.001, vals.max() * 1.4)
        )
        ax.set_xticks(
            range(len(cases)),
            [("V" if name.startswith("video") else "R") + f"{i:02}" for i in cases],
        )
        ax.set_yticks(range(len(groups)), groups)
        ax.set_title(title)
        for (i, j), v in np.ndenumerate(vals):
            ax.text(
                j,
                i,
                f"{v:.2f}",
                ha="center",
                va="center",
                color="white" if v > vals.max() * 0.85 else "#172e4c",
                fontsize=8,
            )
    fig.savefig(root / name.replace(".csv", ".png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    fields = [
        ("stable", "Stable (%)", 100),
        ("failed", "Boundary exits (%)", 100),
        ("final_m", "Final error (cm)", 100),
    ]
    plot(root, "summary.csv", "method", fields)
    plot(root, "by_arm.csv", "arm", fields)
    plot(
        root,
        "video_summary.csv",
        "method",
        [
            ("visible", "Full box visible (%)", 100),
            ("center_rms", "Center RMS (% of crop)", 100),
            ("jitter", "Crop jitter (x1000)", 1000),
        ],
    )

    logs = sorted(root.glob("P*_*/train.csv"))
    if logs:
        fig, axes = plt.subplots(3, 1, figsize=(12, 10), layout="constrained")
        for path in logs:
            with path.open() as f:
                rows = list(csv.DictReader(f))
            for ax, (key, label, scale) in zip(
                axes,
                [
                    ("reward", "Mean training reward", 1),
                    ("R1_final_m", "R01 validation final error (cm)", 100),
                    ("R9_stable", "R09 validation stable (%)", 100),
                ],
            ):
                pairs = [
                    (int(r["step"]), scale * float(r[key])) for r in rows if r[key]
                ]
                if pairs:
                    ax.plot(
                        *zip(*pairs),
                        label=path.parent.name,
                        marker="." if key != "reward" else None,
                    )
                ax.set_ylabel(label)
                ax.grid(alpha=0.2)
        axes[0].legend(ncols=5, fontsize=8)
        axes[-1].set_xlabel("Update")
        fig.savefig(root / "learning.png", dpi=140)
        plt.close(fig)

    paths = sorted(root.glob("R10_*_feedback71.npz"))
    if paths:
        first = paths[0].name.split("_")[1]
        fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
        for path in sorted(root.glob(f"R10_{first}_*.npz")):
            with np.load(path) as f:
                x = f["mean"]
            ax.plot(
                (np.arange(len(x)) + 1) / 50, 100 * x, label=path.stem.split("_", 2)[2]
            )
        ax.set(
            xlabel="Time (s)",
            ylabel="Mean error (cm)",
            title=f"R10 / evaluation seed {first}",
            yscale="log",
        )
        ax.legend(fontsize=7, ncols=2)
        ax.grid(alpha=0.25)
        fig.savefig(root / "long_hold.png", dpi=140)
        plt.close(fig)
