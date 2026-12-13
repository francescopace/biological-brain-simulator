"""Rebuild the motor-spike results for the calibrated Iris pathways."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


BG, INK, DIM = "#101722", "#f4f8fc", "#b4c6da"
CORRECT, ERROR, SILENT = "#58e5c1", "#ffba76", "#50627a"
MODES = {"trained": "As trained", "gain": "Weights ×4",
         "original": "Original delays", "common": "Common delay, 9 ms", "aligned": "Aligned delays"}


def render(summary, output):
    results = json.loads(summary.read_text())
    fig = Figure(figsize=(13, 5.6), facecolor=BG)

    def label(x, y, value, size=11.5, color=DIM, bold=False, align="left"):
        fig.text(x, y, value, color=color, size=size, ha=align, va="center",
                 weight="bold" if bold else "normal")

    def block(x, y, width, height, color):
        fig.add_artist(Rectangle((x, y - height / 2), width, height,
                                 transform=fig.transFigure, facecolor=color))

    label(.04, .91, "Iris   /   Can I restore the motor response?", 19, INK, True)
    label(.04, .82, "20 cortical neurons   ·   Direct pathway disabled   ·   "
          "I classified 150 flowers across five test folds using motor spikes alone.")
    for j, (name, color) in enumerate((("Correct", CORRECT), ("Wrong species", ERROR), ("Silent", SILENT))):
        x = (.04, .16, .33)[j]
        block(x, .73, .016, .025, color)
        label(x + .024, .73, name)

    label(.04, .615, "Cortical outputs", 12, INK, True)
    for x, arm, title in ((.25, "cortical", "Fixed sensory inputs"),
                          (.625, "plastic", "Plastic sensory inputs")):
        label(x, .615, title, 12, INK, True)
        label(x + .335, .615, "Correct", 11.5, CORRECT, True, "right")
        metrics = results["arms"][arm]["metrics"]
        for i, (mode, name) in enumerate(MODES.items()):
            row = metrics[mode]
            total = len(row["predictions"])
            correct, silent = row["test_correct"], row["silent_samples"]
            if total != 150 or not 0 <= correct <= total - silent <= total:
                raise ValueError("Incomplete Iris results")
            y = .53 - i * .082
            if arm == "cortical":
                label(.04, y, name, 12, INK, mode == "aligned")
            left = x
            for n, color in ((correct, CORRECT), (total - correct - silent, ERROR), (silent, SILENT)):
                width = .264 * n / total
                block(left, y, width, .031, color)
                left += width
            label(x + .335, y, str(correct), 12, CORRECT, True, "right")
    block(.04, .407, .92, .002, SILENT)
    label(.04, .085, "I used the same calibrated weights for the last three rows. "
          "I fitted the delays to first spikes on the training flowers.", 11)
    fig.savefig(output, dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("iris-recovery.png"))
    render(**vars(parser.parse_args()))
