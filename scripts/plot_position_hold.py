"""Plot each held-out first episode in local NED coordinates."""

import argparse
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    root = parser.parse_args().run
    fig = plt.figure(figsize=(12, 5), layout="constrained")
    ax = fig.add_subplot(121, projection="3d")
    err = fig.add_subplot(122)
    for i, color in enumerate(["#31766e", "#2555a4", "#cc6429"]):
        x = np.loadtxt(root / f"trace_L{i}.csv", delimiter=",", skiprows=1, ndmin=2)
        p = x[:, 1:4].copy()
        p[:, 2] *= -1
        ax.plot(*p.T, color=color, label=f"L{i}")
        ax.scatter(*p[0], color=color)
        err.plot(x[:, 0], np.linalg.norm(p, axis=1), color=color, label=f"L{i}")
    ax.scatter(0, 0, 0, color="black", marker="x", label="Reference")
    ax.set(
        xlabel="North (m)",
        ylabel="East (m)",
        zlabel="Up (m)",
        title="Position relative to reference",
    )
    ax.legend()
    err.axhline(0.1, color="#777777", linestyle="--", label="0.1 m")
    err.set(
        xlabel="Time (s)",
        ylabel="Position error (m)",
        title="First held-out episode per level",
    )
    err.grid(alpha=0.2)
    err.legend()
    fig.savefig(root / "position.png", dpi=160)


if __name__ == "__main__":
    main()
