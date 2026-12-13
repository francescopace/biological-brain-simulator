"""Plot per-network MNIST readout gains from the initialization study."""

import argparse
import json
import math
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter


BG, INK, DIM, GRID = "#101722", "#f4f8fc", "#b4c6da", "#324359"
TEAL, AMBER = "#58e5c1", "#ffba76"


def scores(report, width, method):
    old = report["comparison"][width]["new_minus_original"][method]["original_per_seed"]
    new = report["models"][width][method]["per_seed"]
    if len(new) != 3 or len(old) != 3 or not all(0 <= v <= 1 for v in old + new):
        raise ValueError("Expected three original and three new validation scores")
    return [100 * value for value in old + new]


def render(summary, output):
    report = json.loads(summary.read_text())
    rows = {w: (scores(report, w, "purity"), scores(report, w, "count")) for w in ("200", "400")}
    values = [v for series in rows.values() for method in series for v in method]
    low, high = math.floor(min(*values, 87) - .3), math.ceil(max(*values, 90) + .3)
    fig = Figure(figsize=(12, 6), facecolor=BG)

    def label(x, y, value, size=11, color=DIM, bold=False, align="left"):
        fig.text(x, y, value, color=color, size=size, ha=align, va="center",
                 weight="bold" if bold else "normal")

    label(.04, .925, "MNIST   /   Does the gain hold up with new weights and delays?", 18, INK, True)
    label(.04, .84, "●  Preferred digit", 12, AMBER, True)
    label(.23, .84, "●  All digits, counts", 12, TEAL, True)
    label(.49, .84, "Each line compares two readouts of the same network.", 11)
    label(.04, .74, "Seed", 11, INK, True)
    seeds = report["streams"] + report["initializations"]
    for i, seed in enumerate(seeds):
        label(.04, .65 - .08*i - (.04 if i >= 3 else 0), str(seed), 12, INK, True)
    for (width, (before, after)), x, target in zip(rows.items(), (.115, .56), (87, 90), strict=True):
        label(x, .74, f"{width} pairs", 12, INK, True)
        label(x+.285, .74, f"Target {target}%", 11, DIM, align="right")
        label(x+.39, .74, "Gain (pp)", 11, INK, True, "right")
        ax = fig.add_axes([x, .17, .285, .52], facecolor=BG)
        ax.set_xlim(low, high)
        ax.set_ylim(-.5, 6)
        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.tick_params(axis="x", colors=DIM, length=0, pad=5, labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID)
        ax.axvline(target, color=INK, linestyle="--", linewidth=1)
        ax.axhline(2.75, color=GRID, linewidth=1)
        for i, (a, b) in enumerate(zip(before, after, strict=True)):
            y = 5.5-i if i < 3 else 5-i
            ax.hlines(y, a, b, color=DIM, lw=2)
            ax.scatter([a, b], [y, y], c=[AMBER, TEAL], edgecolors=BG, s=90, zorder=3)
            label(x+.39, .21 + .08*y, f"{b-a:+.2f}", 12, INK, True, "right")
    label(.04, .047, "Seeds 301–303 are the originals. I changed the initialization for 304–306 and reused the same 5,000 validation images.")
    fig.savefig(output, dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("mnist-initialization.png"))
    render(**vars(parser.parse_args()))
