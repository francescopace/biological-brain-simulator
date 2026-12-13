"""Plot the cortical population used at each epoch and at model selection."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


BG, INK, DIM = "#101722", "#f4f8fc", "#b4c6da"
COLORS = {20: "#293f5d", 40: "#365f83", 60: "#288886", 80: "#58e5c1"}


def render(summary, output):
    report = json.loads(summary.read_text())
    epochs = report["protocol"]["config"]["EPOCHS"]
    seeds = report["seeds"]
    if not report["complete"] or epochs != 15:
        raise ValueError("Expected the complete 15-epoch Iris comparison")
    fig = Figure(figsize=(13, 2.6 + .88 * len(seeds)), facecolor=BG)
    fig.text(.04, .895, "Iris   /   How many cortical neurons did each model use?",
             size=19, weight="bold", color=INK)
    fig.text(.04, .815, "Each cell shows the cortical population during one epoch. "
             "The orange outline marks the model I selected on validation.", size=11.5, color=DIM)
    ax = fig.add_axes([.19, .105, .63, .57], facecolor=BG)
    ax.set_xlim(0, epochs)
    ax.set_ylim(len(seeds) * 2.32 - .32, 0)
    ax.set_axis_off()

    def label(x, y, text, color=DIM, bold=False, align="center"):
        ax.text(x, y, text, ha=align, va="center", color=color, size=11.5,
                weight="bold" if bold else "normal")

    label(-3.55, -.5, "Seed", bold=True, align="left")
    label(-2.2, -.5, "Growth", bold=True, align="left")
    label(epochs + 1.8, -.5, "Test accuracy", bold=True)
    for epoch in range(1, epochs + 1):
        label(epoch - .5, -.5, str(epoch))
    for i, seed in enumerate(seeds):
        label(-3.55, i * 2.32 + 1, str(seed), INK, True, "left")
        for offset, (arm, name) in enumerate([("scheduled", "Preset"), ("adaptive", "Adaptive")]):
            row = report["arms"][arm]["runs"][i]
            y = i * 2.32 + offset
            label(-2.2, y + .5, name, INK, align="left")
            label(epochs + 1.8, y + .5, f'{row["test_accuracy"]:.2%}', INK, True)
            for epoch in range(1, epochs + 1):
                n = 20 * (1 + sum(t < epoch for t in row["births_after_epochs"]))
                selected = epoch == row["selected_epoch"]
                if row["seed"] != seed or (selected and n != row["selected_size"]):
                    raise ValueError("Inconsistent seeds or selected population")
                ax.add_patch(Rectangle((epoch - .95, y + .06), .9, .88, facecolor=COLORS[n],
                                       edgecolor="#ffb965" if selected else "none", linewidth=2.5))
                label(epoch - .5, y + .5, str(n), BG if n == 80 else INK, selected)
    fig.savefig(output, dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("iris-growth.png"))
    render(**vars(parser.parse_args()))
