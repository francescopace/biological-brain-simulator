"""Plot the effect of the confirmed vote on validation and official MNIST rows."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


BG, INK, DIM, GRID = "#101722", "#f4f8fc", "#b4c6da", "#324359"


def render(votes, official, output):
    confirmation = json.loads(votes.read_text())
    final = json.loads(official.read_text())
    if confirmation["adopted"] != "purity" or final["primary"] != "purity":
        raise ValueError("Expected the confirmed purity comparison")
    rows = (("Validation", 400, confirmation["scores"], "#abc6eb"),
            ("Official test", 400, final["models"]["400"], "#58e5c1"),
            ("Official test", 200, final["models"]["200"], "#ffba76"))
    fig = Figure(figsize=(13, 4.7), facecolor=BG)

    def label(x, y, text, size=12, color=DIM, bold=False, align="left"):
        fig.text(x, y, text, ha=align, va="center", color=color, size=size,
                 weight="bold" if bold else "normal")

    label(.04, .90, "MNIST   /   How much does a selective vote help?", 19, INK, True)
    label(.04, .79, "Same frozen networks and 5,000 calibration labels   ·   30,000 training images   ·   "
          "Three seeds per population", 11)
    for x, text in ((.04, "Image set"), (.19, "Pairs"), (.27, "Equal votes"), (.40, "Purity")):
        label(x, .65, text, 12, INK, True)
    label(.54, .65, "Gain in percentage points", 12, INK, True)
    chart = fig.add_axes([.54, .24, .33, .36], facecolor=BG)
    chart.spines[:].set_visible(False)
    chart.set_ylim(-.5, 2.5)
    chart.set_yticks([])
    chart.xaxis.set_major_locator(MaxNLocator(nbins=5))
    chart.tick_params(axis="x", colors=DIM, length=0, pad=5, labelsize=10)
    chart.set_axisbelow(True)
    chart.grid(axis="x", color=GRID)
    chart.axvline(0, color=DIM, lw=1.2)
    for i, (name, width, report, color) in enumerate(rows):
        y = .54 - .12 * i
        left, right = report["equal"]["mean"], report["purity"]["mean"]
        effect = report["purity"]["minus_equal"]
        diff = effect["mean_gain_pp"]
        lo, hi = effect["conditional_image_bootstrap_95_pp"]
        if abs(100 * (right - left) - diff) > 1e-8:
            raise ValueError("Vote difference does not match reported accuracies")
        label(.04, y, name, color=color, bold=True)
        label(.19, y, str(width))
        label(.27, y, f"{left:.2%}", color=INK)
        label(.40, y, f"{right:.2%}", color=INK)
        chart.hlines(2-i, lo, hi, color=color, linewidth=3)
        chart.scatter(diff, 2-i, s=90, color=color, edgecolor=BG, zorder=3)
        label(.96, y, f"{diff:+.2f}", 13, color, True, "right")
    label(.04, .072, "Intervals resample images within digits, keeping the three models together. "
          "They describe uncertainty over images at 95%.", 10.5)
    fig.savefig(output, dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--votes", type=Path, required=True)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("mnist-votes.png"))
    render(**vars(parser.parse_args()))
