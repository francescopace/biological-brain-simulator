"""Rebuild the README weight maps from the power-law runs in BENCHMARKS.md."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np


def neuron_ids(rate):
    """Choose one neuron per digit using only the first 1,000 calibration responses."""
    folder = rate / "seed_301"
    scores = json.loads((folder / "summary.json").read_text())["results"]["budgets"]["1000"]
    assigned = np.asarray(scores["assignments"])
    with np.load(folder / "responses.npz") as responses:
        spikes, labels = responses["readout_spikes"], responses["readout_y"]
    selected = []
    for digit in range(10):
        ids = np.flatnonzero(assigned == digit)
        if not ids.size:
            raise ValueError(f"No neuron assigned to {digit}")
        counts = spikes[labels == digit][:, ids].sum(axis=0)
        selected.append(ids[counts.argmax()])
    return selected


def render(rate, early, late, output, continued=None):
    ids = neuron_ids(rate)
    snapshots = [(early, 1000), (early, 5000), (late, 10000), (late, 20000)]
    if continued is not None:
        snapshots.append((continued, 30000))
    fig = Figure(figsize=(14, 5.55 * len(snapshots) / 4), facecolor="#101722")
    grid = fig.add_gridspec(len(snapshots), 10, left=.134, right=.921, top=.874, bottom=.057,
                            wspace=.052, hspace=.06)
    fig.text(.028, .925, "Images seen", color="#b4c6da", size=13, va="center")
    for row, (root, count) in enumerate(snapshots):
        checkpoint = root / "seed_301" / f"sample_{count:09d}"
        with np.load(checkpoint / "arrays.npz") as arrays:
            maps = arrays["weights"][:, ids].T.reshape(10, 28, 28)
        for digit, weights in enumerate(maps):
            ax = fig.add_subplot(grid[row, digit])
            image = ax.imshow(weights, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
            ax.set_axis_off()
            if row == 0:
                ax.set_title(str(digit), color="#fdfeff", weight="bold", size=15, pad=10)
            if digit == 0:
                ax.text(-.22, .5, f"{count:,}", transform=ax.transAxes,
                        color="#fdfeff", size=15, ha="right", va="center")
    scale = fig.colorbar(image, cax=fig.add_axes([.94, .08, .01, .77]), ticks=[0, .5, 1])
    scale.outline.set_visible(False)
    scale.ax.tick_params(colors="#b4c6da", labelsize=11, length=0, pad=6)
    scale.ax.set_title("Weight", color="#b4c6da", size=11, pad=21)
    fig.savefig(output, dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rate", type=Path, default=Path("results/lif-power-slow"))
    parser.add_argument("--early", type=Path, default=Path("results/lif-curve"))
    parser.add_argument("--late", type=Path, default=Path("results/lif-20k"))
    parser.add_argument("--continued", type=Path, help="Include the 30,000-image checkpoint")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("mnist-weights.png"))
    render(**vars(parser.parse_args()))
