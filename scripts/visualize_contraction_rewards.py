"""Plot the Car contraction-rate comparison from a saved mean_rates.npz."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.tri as tri
import numpy as np
from matplotlib.patches import Patch


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Path to mean_rates.npz")
    args = parser.parse_args(argv)

    with np.load(args.data) as data:
        states = data["states"]
        ref_count, step_count = data["xref"].shape[:2]
        rates = (data["ncm"], data["identity"])

    yaw, speed = states[:, 2:].T
    coordinates = np.column_stack((yaw / (2 * np.pi), speed))
    triangles = tri.Triangulation(*coordinates.T).triangles
    vertices = coordinates[triangles]
    edges = np.linalg.norm(vertices - np.roll(vertices, 1, axis=1), axis=-1)
    mesh = tri.Triangulation(yaw, speed, triangles, mask=edges.max(axis=1) > 0.16)

    max_rate = max(0.01, *(rate.max() for rate in rates))
    levels = ticker.MaxNLocator(nbins=14, steps=[1, 2, 2.5, 5, 10]).tick_values(0, max_rate)
    # Keep exact zero in the first colored band.
    levels[0] = np.nextafter(0.0, -np.inf)
    gray = "#b7bec5"
    cmap = plt.get_cmap("viridis").with_extremes(under=gray)

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "text.color": "#1d2833", "pdf.fonttype": 42})
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.078, right=0.85, bottom=0.21, top=0.73, wspace=0.16)
    figure.text(0.078, 0.925, f"Car · Mean contraction rate over {ref_count} references",
                fontsize=20, fontweight="bold")
    figure.text(0.078, 0.85,
                rf"At each sampled state, $\lambda-\delta$ is averaged over {step_count} steps per trajectory and {ref_count} trajectories",
                fontsize=11, color="#475467")

    for ax, rate, label in zip(axes, rates, ("Learned NCM", r"Identity metric $M=I$"), strict=True):
        filled = ax.tricontourf(mesh, rate, levels=levels, cmap=cmap, extend="min")
        ax.scatter(yaw, speed, s=2.5, alpha=0.20, color="black", linewidths=0)
        ax.set_title(label, loc="left", pad=13, fontsize=14, fontweight="bold")
        ax.set(xlabel="Yaw (rad)", xlim=(-np.pi, np.pi), ylim=(1, 2))
        ax.set_xticks(np.linspace(-np.pi, np.pi, 5), [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"])
        ax.set_yticks([1, 1.25, 1.5, 1.75, 2])
    axes[0].set_ylabel("Speed (m/s)")
    bar_ax = figure.add_axes([0.873, 0.21, 0.017, 0.52])
    ticks = levels[::2].copy()
    ticks[0] = 0
    figure.colorbar(filled, cax=bar_ax, ticks=ticks).set_label(r"Mean rate ($\mathrm{s}^{-1}$)", rotation=270, labelpad=15)
    figure.text(0.078, 0.063, f"Projection of {len(states):,} fixed states sampled uniformly in position, yaw, and speed",
                fontsize=10, color="#475467")
    figure.legend(handles=[Patch(facecolor=gray, label="Below zero")], loc="lower right",
                  bbox_to_anchor=(0.94, 0.045), fontsize=10, frameon=False)

    for extension in ("png", "pdf"):
        figure.savefig(args.data.with_name(f"mean_contraction_rate.{extension}"), dpi=190, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
