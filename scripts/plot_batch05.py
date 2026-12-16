"""Plot only completed stages, excluding smoke runs from scientific interpretation."""

from pathlib import Path
import argparse, json
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    root = p.parse_args().root
    cfg = json.loads((root / "manifest.json").read_text())
    for stage in cfg["stages"]:
        folder = root / stage
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
        left, right = axes
        if stage == "A":
            f = pd.read_csv(folder / "window_sensitivity.csv")
            f = f[f["case"] == 3].copy()
            f["family"] = f.method.str.replace(r"_[0-9]+$", "", regex=True)
            f = f[f.method.str.startswith("P") | (f.method == "feedback71")]
            agg = f.groupby(["family", "frames"])[
                ["stable", "pos_pass", "speed_pass", "attitude_pass"]
            ].mean()
            agg.stable.unstack(0).plot(ax=left, marker="o")
            left.set(
                xscale="log",
                xlabel="Trailing frames (50 Hz)",
                ylabel="Pass fraction",
                title="R03 / joint threshold",
            )
            agg.xs(50, level="frames").plot.bar(ax=right, rot=35)
            right.set(title="R03 / last second", ylabel="Pass fraction")
        elif stage == "B":
            f = pd.read_csv(folder / "distribution_summary.csv")
            for ax, col in zip(axes, ["stable", "final_m"]):
                f.groupby(["case", "arm"])[col].mean().unstack().plot.bar(ax=ax, rot=0)
                ax.set(title=col, xlabel="Hold scenario")
        else:
            f = pd.read_csv(folder / "sample_efficiency.csv")
            for (arm, seed), g in f.groupby(["arm", "seed"]):
                right.plot(g.seconds, g.validation, alpha=0.6, label=f"{arm} {seed}")
            f.groupby(["steps", "arm"]).validation.mean().unstack().plot(ax=left)
            left.set(xlabel="Interactions", ylabel="Validation return")
            right.set(xlabel="Training seconds", ylabel="Validation return")
            right.legend(fontsize=7, ncols=2)
        fig.suptitle(
            ("SMOKE ONLY / " if cfg["smoke"] else "")
            + stage
            + (" / Pendulum-v1" if stage in "CDE" else " / fixed hold")
        )
        fig.savefig(folder / "overview.png", dpi=145)
        plt.close(fig)


if __name__ == "__main__":
    main()
