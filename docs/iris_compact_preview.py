"""Compare paired Iris test scores and counted neuron updates."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


BG, INK, DIM, GRID = "#101722", "#f4f8fc", "#b4c6da", "#324359"
LABELS = {"fixed10": "Fixed 10", "adaptive": "Adaptive", "preset": "Preset 10 → 20",
          "fixed20": "Fixed 20", "reference": "Preset 20 → 40"}


def render(summary, output):
    results = json.loads(summary.read_text())
    if not results["complete"]:
        raise ValueError("Expected complete compact study")
    arms = results["arms"]
    reference = arms["reference_plain"]["cost"]["neuron_updates"]
    fig = Figure(figsize=(13, 5.6), facecolor=BG)

    def text(x, y, value, color=DIM, size=11, bold=False, align="left"):
        fig.text(x, y, value, color=color, size=size, ha=align, va="center",
                 weight="bold" if bold else "normal")

    text(.04, .91, "Iris   /   Test accuracy and the cost of growth", INK, 19, True)
    text(.04, .815, "Five test folds   ·   150 flowers   ·   80 sensory and 3 motor neurons in every model")
    text(.04, .705, "Cortical neurons", INK, 12, True)
    text(.29, .705, "R-STDP", INK, 12, True, "right")
    text(.403, .705, "Calibrated", INK, 12, True, "right")
    text(.47, .705, "Training updates across all neurons", INK, 12, True)
    for i, (name, label) in enumerate(LABELS.items()):
        plain, weighted = (arms[f"{name}_{key}"] for key in ("plain", "weighted"))
        if plain["cost"] != weighted["cost"]:
            raise ValueError("The two readouts must share training")
        y = .603 - i * .093
        ratio = plain["cost"]["neuron_updates"] / reference
        color = {"fixed10": "#58e5c1", "adaptive": "#ffba76"}.get(name, "#abc6eb")
        if name == "adaptive":
            sizes = [r["size"] for r in plain["runs"]]
            label = f"Adaptive {min(sizes)}–{max(sizes)}"
        text(.04, y, label, color, 12, True)
        text(.29, y, f'{plain["test_accuracy"]:.2%}', INK, 12, False, "right")
        text(.403, y, f'{weighted["test_accuracy"]:.2%}', color, 12, True, "right")
        for width, fill in ((1, GRID), (ratio, color)):
            fig.add_artist(Rectangle((.47, y - .014), .405 * width, .028,
                                     facecolor=fill, transform=fig.transFigure))
        text(.964, y, f"{ratio:.1%}", INK, 11, False, "right")
    text(.04, .115, "I calibrated the direct sensory connections using training labels. I selected each column's checkpoints on validation.")
    text(.04, .056, "Bars include training and growth probes, relative to the 20 → 40 reference. They exclude validation and testing.")
    fig.savefig(output, dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("iris-compact.png"))
    render(**vars(parser.parse_args()))
