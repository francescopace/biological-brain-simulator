"""Compare validation selectivity of new cells with held-out classification."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


BG, INK, DIM, GRID = "#101722", "#f4f8fc", "#b4c6da", "#324359"
GROWING = {"random": ("Original weights", "#abc6eb"), "uniform": ("Uniform", "#ffba76"),
           "focused": ("Low margin", "#58e5c1")}


def render(summary, output):
    data = json.loads(summary.read_text())
    arms = data["arms"]
    if not data["complete"] or any("validation_spike_margins" not in row
                                   for key in GROWING for row in arms[key]["runs"]):
        raise ValueError("Summarize all folds with --verify-checkpoints first")
    fig = Figure(figsize=(13, 5), facecolor=BG)
    fig.text(.04, .895, "Iris   /   Do specialized neurons improve classification?",
             size=19, weight="bold", color=INK)
    fig.text(.04, .774, "New neurons on validation flowers", size=13, weight="bold", color=INK)
    fig.text(.615, .774, "Classifier on held-out flowers", size=13, weight="bold", color=INK)
    ax = fig.add_axes([.18, .268, .36, .44], facecolor=BG)
    ax.spines[:].set_visible(False)
    ax.set_ylim(-.5, 2.5)
    ax.set_yticks([2, 1, 0], [name for name, _ in GROWING.values()])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.tick_params(colors=DIM, length=0, pad=9, labelsize=10.5)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=GRID)
    ax.axvline(0, color=DIM, linewidth=1)
    for i, (key, (_, color)) in enumerate(GROWING.items()):
        margins = [m for r in arms[key]["runs"] for m in r["validation_spike_margins"]]
        x, counts = np.unique(margins, return_counts=True)
        ax.scatter(x, np.full_like(x, 2 - i), s=counts * 11, color=color, alpha=.68)
        ax.scatter(np.mean(margins), 2 - i, marker="D", s=62, color=INK, edgecolor=BG)
    ax.set_xlabel("Mean spikes per flower, target minus rival", labelpad=10, color=DIM, size=11)
    fig.text(.04, .064, "Larger dots represent more cells. White diamonds mark the means.", color=DIM, size=10)
    rows = {"fixed": ("Fixed 20", INK), **GROWING, "logistic": ("Logistic regression", INK)}
    for i, (arm, (name, color)) in enumerate(rows.items()):
        y = .645 - i * .103
        fig.text(.615, y, name, size=11.5, color=color)
        fig.text(.875, y, f'{arms[arm]["test_correct"]} / {data["test_presentations"]}',
                 size=11.5, ha="right", color=DIM)
        fig.text(.965, y, f'{arms[arm]["test_accuracy"]:.2%}', size=11.5,
                 ha="right", weight="bold", color=color)
    fig.text(.615, .064, "The three growing networks each used 40 cortical neurons.", color=DIM, size=10)
    fig.savefig(output, dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("iris-specialization.png"))
    render(**vars(parser.parse_args()))
