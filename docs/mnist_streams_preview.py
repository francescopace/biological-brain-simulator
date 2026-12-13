"""Plot matched changes in all-digit count accuracy for the MNIST stream study."""

import argparse
import json
import math
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


BG, INK, DIM, GRID = "#101722", "#f4f8fc", "#b4c6da", "#324359"
ARMS = (("order", "Image order", "#ffba76"), ("spikes", "Input spikes", "#abc6eb"),
        ("both", "Both", "#58e5c1"))


def point(row):
    d = row["comparison"]["new_minus_original"]["count"]
    accuracy = 100 * row["model"]["count"]["mean"]
    delta = d["mean_gain_pp"]
    lo, hi = d["interval_pp"]
    if (not lo <= delta <= hi or not math.isclose(accuracy - delta, 100*d["original_mean"])
            or len(d["seed_gains_pp"]) != 3):
        raise ValueError("Inconsistent paired comparison")
    return accuracy, delta, lo, hi


def render(summary, output):
    groups = json.loads(summary.read_text())["groups"]
    bound = max(abs(v) for rows in groups.values() for row in rows.values() for v in point(row)[2:])
    limit = max(.5, math.ceil((bound+.05)*4)/4)
    fig = Figure(figsize=(12.8, 5.3), facecolor=BG)

    def label(x, y, value, size=11, color=DIM, bold=False, align="left"):
        fig.text(x, y, value, color=color, size=size, ha=align, va="center",
                 weight="bold" if bold else "normal")

    label(.04, .91, "MNIST   /   How much does the training sequence matter?", 19, INK, True)
    label(.04, .815, "I changed the training inputs while keeping initial weights, delays and validation images fixed.")
    label(.04, .665, "What changed", 12, INK, True)
    for i, (_, name, color) in enumerate(ARMS):
        label(.04, .54 - .128*i, name, 12, color, True)
    for width, x in (("200", .202), ("400", .602)):
        rows = groups[width]
        original = rows["both"]["comparison"]["new_minus_original"]["count"]["original_mean"]
        label(x, .665, f"{width} pairs", 12, INK, True)
        label(x+.354, .665, f"Original  {100*original:.2f}%", 11, DIM, align="right")
        ax = fig.add_axes([x, .22, .21, .384], facecolor=BG)
        ax.set_ylim(-.5, 2.5)
        ax.set_xlim(-limit, limit)
        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, symmetric=True))
        ax.tick_params(axis="x", colors=DIM, length=0, pad=5, labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID)
        ax.axvline(0, color=INK, linestyle="--", linewidth=1.2)
        for i, (arm, _, color) in enumerate(ARMS):
            accuracy, delta, low, high = point(rows[arm])
            ax.hlines(2-i, low, high, color=color, lw=3)
            ax.scatter(delta, 2-i, color=color, edgecolor=BG, s=90, zorder=3)
            label(x+.28, .54 - .128*i, f"{delta:+.2f}", 11.5, color, True, "right")
            label(x+.354, .54 - .128*i, f"{accuracy:.2f}%", 11.5, INK, True, "right")
    label(.04, .105, "Dots show the change in percentage points for the all-digit count rule. The last column gives mean accuracy.")
    label(.04, .048, "Lines show paired 95% intervals over the same 5,000 validation images for three initializations per size.")
    fig.savefig(output, dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("mnist-streams.png"))
    render(**vars(parser.parse_args()))
