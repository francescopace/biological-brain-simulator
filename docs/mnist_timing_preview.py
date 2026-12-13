"""Render paired MNIST validation results from a completed confirmation study."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


BG, INK, DIM, GRID = "#101722", "#f4f8fc", "#b4c6da", "#324359"
TEAL, AMBER, BLUE, PURPLE = "#58e5c1", "#ffba76", "#abc6eb", "#ceabff"
NAMES = {"first": "First event", "latency": "First-spike latency", "early_rank": "Earlier ranks",
         "late_rank": "Later ranks", "early_time": "Earlier spikes", "late_time": "Later spikes",
         "halves": "Two time windows"}


def render(summary, output):
    report = json.loads(summary.read_text())
    models, timing = report["models"], report["timing"]
    styles = [("purity", "Preferred digit", BLUE), ("count", "All digits, counts", TEAL),
              (timing, NAMES[timing], AMBER), ("logistic", "Logistic regression", PURPLE)]
    fig = Figure(figsize=(13, 5.7), facecolor=BG)

    def label(x, y, value, size=11.5, color=DIM, bold=False, align="left"):
        fig.text(x, y, value, color=color, size=size, ha=align, va="center",
                 weight="bold" if bold else "normal")

    label(.04, .91, "MNIST   /   How much can I read from the same spikes?", 19, INK, True)
    label(.04, .82, "5,000 new validation images   ·   5,000 calibration labels   ·   "
          "I froze three networks of each size after 30,000 images.")
    label(.04, .695, "Readout", 12, INK, True)
    for i, (_, name, color) in enumerate(styles):
        label(.04, .575-i*.10, name, 12, color, True)
    bounds = [x for model in models.values() for method, _, _ in styles for x in model[method]["interval_pct"]]
    for width, x0, target in (("200", .245, 87), ("400", .62, 90)):
        label(x0, .695, f"{width} pairs", 12, INK, True)
        label(x0+.337, .695, f"Target  {target}%", 11, DIM, align="right")
        ax = fig.add_axes([x0, .225, .25, .4], facecolor=BG)
        ax.set_ylim(-.5, 3.5)
        ax.set_xlim(min(min(bounds), 87)-.45, max(max(bounds), 90)+.45)
        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.tick_params(axis="x", colors=DIM, length=0, pad=6, labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID)
        ax.axvline(target, color=INK, linestyle="--", linewidth=1.1)
        ax.axhline(.5, color=GRID, linewidth=1)
        for i, (method, _, color) in enumerate(styles):
            score = models[width][method]
            low, high = score["interval_pct"]
            mean = score["mean"] * 100
            if (not 0 <= low <= mean <= high <= 100 or len(score["correct"]) != 3
                    or abs(sum(score["correct"])/150 - mean) > 1e-8):
                raise ValueError("Expected three complete 5,000-image runs")
            ax.hlines(3-i, low, high, color=color, linewidth=3)
            ax.scatter(mean, 3-i, color=color, edgecolor=BG, s=90, zorder=3)
            label(x0+.337, .575-i*.1, f"{mean:.2f}%", 12, color, True, "right")
    label(.04, .107, "Each dot shows mean accuracy. Lines show 95% intervals over images for these networks.", 11)
    label(.04, .052, "The last row uses a separate supervised classifier on the square roots of the spike counts.", 11)
    fig.savefig(output, dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("mnist-timing.png"))
    render(**vars(parser.parse_args()))
