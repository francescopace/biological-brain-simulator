"""Plot the five-arm growth pilot and the first ten recruited cells of seed 301."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
import numpy as np


ARMS = {"fixed100": "Fixed 100", "guided": "Spike-guided growth", "random": "Random growth",
        "fixed200": "Fixed 200", "fixed400": "Fixed 400"}
INK, DIM, GRID, BG = "#f4f8fc", "#b4c6da", "#324359", "#101722"


def render(root, output):
    study = json.loads((root / "summary.json").read_text())
    rows = study["arms"]
    fig = Figure(figsize=(13, 8), facecolor=BG)
    fig.text(.035, .95, "MNIST   /   Growing a spiking network", color=INK, size=21, weight="bold")
    fig.text(.035, .904, f'{study["completed"]:,} training images     ·     {study["calibration"]:,} labels'
             f'     ·     {study["validation"]:,} validation images     ·     {len(study["seeds"])} seeds',
             color=DIM, size=13)
    # Share row positions across the dot plot and cost bars. The three
    # seeds see the same validation rows, so each point represents a run.
    accuracy = fig.add_axes([.218, .58, .304, .236])
    work = fig.add_axes([.656, .58, .244, .236])
    for ax, title in ((accuracy, "Validation accuracy"), (work, "Training workload vs. fixed 400")):
        ax.set_facecolor(BG)
        ax.set_ylim(len(ARMS) - .5, -.5)
        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, color=GRID, lw=.7)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.tick_params(colors=DIM, length=0, pad=6, labelsize=10)
        ax.set_title(title, fontsize=14, color=INK, loc="left", weight="bold", pad=10)
    accuracy.set_yticks(range(len(ARMS)), list(ARMS.values()), color=INK, fontsize=13)
    accuracy.tick_params(axis="y", pad=14)
    work.set_xlim(0, 1)
    work.set_xticks(np.linspace(0, 1, 5))
    for j, arm in enumerate(ARMS):
        row = rows[arm]
        color = {"guided": "#58e5c1", "random": "#f8bb72"}.get(arm, "#abc6eb")
        runs = row["per_seed"]
        accuracy.plot([min(runs), max(runs)], [j, j], color=color, lw=1.5)
        accuracy.scatter(runs, [j] * len(runs), facecolor=BG, edgecolor=color, s=35, zorder=3)
        accuracy.scatter(row["mean_accuracy"], j, color=color, marker="D", s=48, zorder=4)
        fraction = row["means"]["pair_attempts"] / rows["fixed400"]["means"]["pair_attempts"]
        work.barh(j, fraction, height=.42, color=color)
        for ax, label in ((accuracy, f'{row["mean_accuracy"]:.2%}'), (work, f"{fraction:.1%}")):
            ax.text(1.05, j, label, transform=ax.get_yaxis_transform(), va="center", color=color, size=12)
    fig.text(.218, .506, "○  Individual run      ◆  Mean", color=DIM, size=11)
    fig.text(.656, .506, "Sum of E/I pairs across all attempts", color=DIM, size=11)
    fig.text(.035, .436, "Input weights of the first ten new cells", color=INK, size=15, weight="bold")
    fig.text(.965, .436, "Seed 301   /   same cell indices in each row", ha="right", color=DIM, size=11)
    axes = fig.add_gridspec(3, 10, left=.219, right=.916, top=.406, bottom=.061, hspace=.06, wspace=.06)
    stages = [("guided", study["calibration"]), ("guided", study["completed"]), ("random", study["completed"])]
    for i, (arm, point) in enumerate(stages):
        folder = root / arm / "seed_301" / f"sample_{point:09d}"
        with np.load(folder / "arrays.npz") as data:
            maps = data["weights"][:, 100:110].T.reshape(10, 28, 28)
        for j, field in enumerate(maps):
            ax = fig.add_subplot(axes[i, j])
            image = ax.imshow(field, vmin=0, vmax=1, cmap="magma", interpolation="nearest")
            ax.set_axis_off()
            if j == 0:
                ax.text(-.18, .5, f"{arm.capitalize()}  ·  {point:,}", color=INK,
                        ha="right", va="center", size=13, transform=ax.transAxes)
    scale = fig.colorbar(image, cax=fig.add_axes([.936, .07, .008, .323]), ticks=[0, .5, 1])
    scale.outline.set_visible(False)
    scale.ax.tick_params(colors=DIM, length=0, pad=5, labelsize=10)
    fig.savefig(output, dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/lif-growth"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("mnist-growth.png"))
    render(**vars(parser.parse_args()))
