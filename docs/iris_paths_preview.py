"""Separate the Iris motor decisions from the cortical spike diagnostic."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


BG, INK, DIM, GRID = "#101722", "#f4f8fc", "#b4c6da", "#324359"
LABELS = {"both": "Both paths", "direct": "Direct only",
          "cortical": "Cortex only", "plastic": "Cortex only, plastic inputs"}


def render(summary, output):
    results = json.loads(summary.read_text())
    if not results["complete"] or set(results["arms"]) != set(LABELS):
        raise ValueError("Expected the complete four-way Iris study")
    fig = Figure(figsize=(13, 5), facecolor=BG)

    def label(x, y, value, size=11.5, color=DIM, bold=False, align="left"):
        fig.text(x, y, value, color=color, size=size, ha=align, va="center",
                 weight="bold" if bold else "normal")

    label(.04, .91, "Iris   /   Can I read the species from cortical spikes?", 19, INK, True)
    label(.04, .815, "20 cortical neurons   ·   Five test folds   ·   150 flowers   ·   "
          "I trained each network from scratch without sensory calibration.")
    label(.04, .686, "Paths to the output", 12, INK, True)
    label(.335, .686, "Motor predictions", 12, "#58e5c1", True)
    label(.665, .686, "Separate cortical decoder", 12, "#ffba76", True)
    for i, (name, title) in enumerate(LABELS.items()):
        record = results["arms"][name]
        y = .575 - i * .112
        label(.04, y, title, 12, INK)
        for key, x, color in (("motor", .335, "#58e5c1"), ("probe", .665, "#ffba76")):
            row = record[key]
            if len(row["predictions"]) != 150:
                raise ValueError("Incomplete test coverage")
            for value, fill in ((150, GRID), (row["test_correct"], color)):
                fig.add_artist(Rectangle((x, y - .018), .18 * value / 150, .036,
                                         facecolor=fill, transform=fig.transFigure))
            silent = row["silent_samples"] == 150
            text = "All silent" if silent else f'{row["test_correct"]} / 150'
            label(x + .295, y, text, 11.5, "#ff9292" if silent else INK, True, "right")
    label(.04, .125, "Each row compares the two predictions on the same checkpoints. I selected each network's epoch on validation.", 11)
    label(.04, .058, "I fitted a separate logistic regression on cortical spike counts from the training flowers. "
          "It never drove the motor neurons.", 11)
    fig.savefig(output, dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("iris-paths-trained.png"))
    render(**vars(parser.parse_args()))
