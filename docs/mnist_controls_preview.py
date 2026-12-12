"""Plot the measured accuracy and paired effects of the recruitment controls."""

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import blended_transform_factory
import numpy as np
from scipy.optimize import linear_sum_assignment


ROWS = {
    "groups": "Uniform sample, spike groups",
    "pixels": "Uniform sample, pixel groups",
    "single": "One random image per pair",
    "random": "Random weights",
    "matched": "Fixed at final size (133–136)",
    "fixed134": "Fixed 134",
}
BG, INK, DIM, GRID = "#101722", "#f4f8fc", "#b4c6da", "#324359"


def first_prototypes(root, pilot, seed, point):
    """Undo the common random contribution, then match the two sets by cosine."""
    path = Path(f"seed_{seed}") / f"sample_{point:09d}"
    folders = [pilot / "guided" / path, root / "groups" / path, pilot / "random" / path]
    meta = [json.loads((f / "metadata.json").read_text())["metadata"] for f in folders]
    if not all(m["events"] == meta[0]["events"] and m["plan_sha256"] == meta[0]["plan_sha256"]
               for m in meta):
        raise ValueError("Mismatched first birth cohorts")
    k = meta[0]["events"][0]["added"]
    if not k:
        raise ValueError("No births in the first block")
    weights = []
    for folder in folders:
        with np.load(folder / "arrays.npz") as arrays:
            weights.append(arrays["weights"][:, -k:].T)
    if any((w >= 1.).any() for w in weights[:2]):
        raise ValueError("Cannot recover prototypes after weight clipping")
    a, b = [w - .65 * weights[2] for w in weights[:2]]
    for x in (a, b):
        x /= np.linalg.norm(x, axis=1, keepdims=True)
    similarity = a @ b.T
    i, j = linear_sum_assignment(-similarity)
    return a[i], b[j], similarity[i, j]


def render(root, pilot, output):
    result = json.loads((root / "summary.json").read_text())
    means = {k: v["mean_accuracy"] for k, v in result["arms"].items()}
    fig = Figure(figsize=(13, 8.6), facecolor=BG)
    fig.text(.035, .934, "MNIST   /   Does coverage-based selection help?", color=INK,
             size=20, weight="bold")
    fig.text(.035, .882, f'Guided growth   {means["guided"]:.2%}      ·      '
             f'{result["completed"]:,} training images      ·      {result["calibration"]:,} labels'
             f'      ·      {result["validation"]:,} validation images      ·      {len(result["seeds"])} seeds',
             color=DIM, size=12)
    ax = fig.add_axes([.51, .477, .323, .322], facecolor=BG)
    ax.spines[:].set_visible(False)
    ax.set_ylim(len(ROWS) - .5, -.5)
    ax.set_yticks([])
    ax.tick_params(axis="x", colors=DIM, length=0, pad=8, labelsize=10)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    ax.xaxis.grid(True, color=GRID, lw=.7)
    ax.axvline(0, color=INK, lw=1.05)
    row_coordinates = blended_transform_factory(fig.transFigure, ax.transData)
    ax.plot([.035, .965], [3.5, 3.5], transform=row_coordinates, clip_on=False, color=GRID, lw=.8)
    for x, label in ((.035, "Control"), (.36, "Accuracy"), (.51, "Guided minus control (points)"),
                     (.864, "Difference")):
        fig.text(x, .815, label, color=DIM, size=12, weight="bold")
    for j, (key, name) in enumerate(ROWS.items()):
        effect = result["guided_minus"][key]
        lo, hi = effect["conditional_image_bootstrap_95_pp"]
        gap = effect["mean_gain_pp"]
        color = "#58e5c1" if key == "groups" else "#abc6eb"
        ax.plot([lo, hi], [j, j], color=color, lw=2, marker="|", ms=10, mew=1.6)
        ax.scatter(gap, j, color=color, marker="D", s=58, zorder=3)
        for x, text in ((.035, name), (.36, f"{means[key]:.2%}"), (.864, f"{gap:+.2f}")):
            ax.text(x, j, text, va="center", color=color if key == "groups" else INK,
                    transform=row_coordinates, size=12)
    fig.text(.035, .39, "Green marks the primary comparison. Lines show paired 95% intervals over images. "
             "Positive differences favor guided growth.", size=11, color=DIM)
    pairs = [first_prototypes(root, pilot, s, result["calibration"]) for s in result["seeds"]]
    sims = np.concatenate([p[2] for p in pairs])
    print("First cohort", len(sims), "median cosine", np.median(sims), "at least 0.90", sum(sims >= .90))
    fig.text(.035, .314, "What the two methods picked at the first growth step",
             size=15, color=INK, weight="bold")
    grid = fig.add_gridspec(2, 10, left=.214, right=.965, top=.288, bottom=.071, wspace=.06, hspace=.06)
    a, b, _ = pairs[0]
    vmax = max(a[:10].max(), b[:10].max())
    for row, (fields, label) in enumerate(((a, "Guided"), (b, "Uniform sample"))):
        for col, field in enumerate(fields[:10]):
            panel = fig.add_subplot(grid[row, col])
            panel.imshow(field.reshape(28, 28), cmap="magma", vmin=0., vmax=vmax, interpolation="nearest")
            panel.set_axis_off()
            if not col:
                panel.text(-.18, .5, label, color=INK, size=12, va="center", ha="right", transform=panel.transAxes)
    fig.text(.035, .029, f'Seed {result["seeds"][0]}   ·   First ten guided prototypes and their one-to-one '
             'cosine matches. Both rows use normalized input spike counts.', color=DIM, size=11)
    fig.savefig(output, dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/lif-controls"))
    parser.add_argument("--pilot", type=Path, default=Path("results/lif-growth"))
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("mnist-controls.png"))
    render(**vars(parser.parse_args()))
