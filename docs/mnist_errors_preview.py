"""Plot errors by the correct digit's rank and by the most confused pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


BG, INK, DIM = "#101722", "#f4f8fc", "#b4c6da"
TEAL, AMBER, BLUE, ROSE = "#58e5c1", "#ffba76", "#abc6eb", "#ff9292"


def render(summary, output):
    models = json.loads(summary.read_text())["populations"]
    rows = [models[w]["purity"] for w in ("200", "400")]
    groups = [("second", "Second place", TEAL), ("lower", "Third or lower, positive vote", BLUE),
              ("missing", "No vote for the true digit", ROSE)]
    errors = [r["n"] - r["correct"] for r in rows]
    matrices = []
    for row, total in zip(rows, errors, strict=True):
        counts = np.asarray(row["confusion"])[:, :10]
        if (row["n"] != 15_000 or counts.sum() != row["n"] or counts.trace() != row["correct"]
                or sum(row[k] for k, _, _ in groups) != total or total <= 0):
            raise ValueError("Expected complete validation scores and matching error counts")
        matrices.append(counts + counts.T)
    combined = matrices[0] + matrices[1]
    pairs = sorted(((i, j) for i in range(10) for j in range(i + 1, 10)),
                   key=lambda pair: -combined[pair])[:5]
    fig = Figure(figsize=(13, 6), facecolor=BG)

    def label(x, y, text, size=12, color=DIM, bold=False, align="left"):
        fig.text(x, y, text, ha=align, va="center", color=color, size=size,
                 weight="bold" if bold else "normal")

    def bar(x, y, width, height, color):
        fig.add_artist(Rectangle((x, y - height / 2), width, height, facecolor=color,
                                 transform=fig.transFigure))

    label(.04, .925, "MNIST   /   When I get a digit wrong, where does the right answer rank?", 18, INK, True)
    label(.04, .842, "Purity weighting   ·   5,000 repeated validation images   ·   "
          "Three networks per size   ·   15,000 predictions per row", 11.5)
    for x, (_, name, color) in zip((.16, .37, .68), groups, strict=True):
        bar(x, .745, .011, .024, color)
        label(x + .018, .745, name, 11.5, color, True)
    for y, row, total, width in zip((.655, .55), rows, errors, (200, 400), strict=True):
        label(.04, y, f"{width} pairs", 12, INK, True)
        x = .16
        for key, _, color in groups:
            length = .68 * row[key] / max(errors)
            bar(x, y, length, .073, color)
            label(x + length / 2, y, f"{row[key]:,}", 12, BG, True, "center")
            x += length
        label(.96, y, f"{total:,} errors", 12, INK, True, "right")

    label(.04, .42, "Most common confusions", 14, INK, True)
    label(.32, .42, "I counted both directions and ranked the pairs across both sizes.", 11.5)
    peak = max(matrix[pair] for matrix in matrices for pair in pairs)
    for j, pair in enumerate(pairs):
        x = .16 + .166 * j
        label(x, .33, f"{pair[0]} ↔ {pair[1]}", 12, INK, True)
        for y, color, width, matrix in zip((.252, .185), (AMBER, TEAL), (200, 400), matrices, strict=True):
            if j == 0:
                label(.04, y, f"{width} pairs", 11.5, color, True)
            value = matrix[pair]
            length = .107 * value / peak
            bar(x, y, length, .033, color)
            label(x + length + .008, y, str(value), 11.5, INK)
    label(.04, .071, "Only digits with positive scores enter the ranking. "
          "A second-place finish shows what a perfect choice between two candidates could recover.", 10.6)
    fig.savefig(output, dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("mnist-errors.png"))
    render(**vars(parser.parse_args()))
