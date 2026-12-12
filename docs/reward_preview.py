"""Show the validation traces used to select Iris and grid checkpoints."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

BG, INK, DIM, GRID = "#101722", "#f4f8fc", "#b4c6da", "#324359"
COLORS = ("#58e5c1", "#f8bb72", "#abc6eb")


def series(root, task, seed):
    data = json.loads((root / f"{task}-{seed}" / "summary.json").read_text())
    config = data["config"]
    if not data["complete"] or not data["source_unchanged"] or config["SEED"] != seed:
        raise ValueError(f"Check completion and seed for {task}-{seed}")
    if task == "iris":
        points = data["epochs"]
        x = [r["epoch"] for r in points]
        y = [r["validation"]["spike_accuracy"] for r in points]
        chosen = data["best_epoch"]
        expected = list(range(1, config["EPOCHS"] + 1))
    else:
        points = data["checkpoints"]
        x = [r["episode"] for r in points]
        y = [r["spike_only_success_rate"] for r in points]
        chosen = data["best_episode"]
        expected = [*range(config["CHECKPOINT_INTERVAL"], config["EPISODES"],
                           config["CHECKPOINT_INTERVAL"]), config["EPISODES"]]
    if x != expected or chosen not in x:
        raise ValueError(f"Incomplete checkpoint history for {task}-{seed}")
    return x, y, chosen


def render(root, output):
    fig = Figure(figsize=(13, 4.65), facecolor=BG)
    panels = [
        ("iris", .075, "Iris   /   Accuracy on 24 validation flowers", "Training epoch"),
        ("grid", .56, "Grid   /   Success on 40 selection starts", "Training episode"),
    ]
    for task, left, title, xlabel in panels:
        ax = fig.add_axes([left, .27, .395, .56], facecolor=BG)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=.8)
        ax.tick_params(colors=DIM, length=0, pad=7, labelsize=10)
        ax.set_title(title, fontsize=14, loc="left", color=INK, weight="bold", pad=15)
        ax.set_xlabel(xlabel, labelpad=8, color=DIM, size=11)
        ax.set_ylim(-.045, 1.055)
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        for i, (seed, color) in enumerate(zip((301, 302, 303), COLORS)):
            x, y, chosen = series(root, task, seed)
            ax.plot(x, y, color=color, lw=2, marker=".", ms=6)
            ax.scatter(chosen, y[x.index(chosen)], s=170 - i * 55, facecolors="none",
                       edgecolors=color, linewidths=1.6, zorder=5)
            if task == "iris":
                fig.text(.045 + .11 * i, .044, f"●  Seed {seed}", color=color, size=11)
        ax.set_xticks(x[::2] if task == "iris" else x)
    fig.text(.405, .044, "Rings mark selected checkpoints. Both panels use spike-only decisions.",
             color=DIM, size=11)
    fig.savefig(output, dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/iris-grid"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("reward-learning.png"))
    render(**vars(parser.parse_args()))
