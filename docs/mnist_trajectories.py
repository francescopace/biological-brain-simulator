"""Rebuild the MNIST population and learning figures from saved studies."""

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

INK, DIM, GRID, BG = "#f4f8fc", "#b4c6da", "#324359", "#101722"
MINT, BLUE, GOLD = "#58e5c1", "#abc6eb", "#f8bb72"


def read(path):
    return json.loads(path.read_text())


def left_panel(fig, x, values, ticks):
    """Show the range across runs and their mean on the same axis."""
    ax = fig.add_axes([.071, .205, .396, .56], facecolor=BG)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.tick_params(colors=DIM, length=0, pad=8, labelsize=11)
    ax.set_xticks(ticks, [f"{i // 1000}k" if i else "0" for i in ticks])
    ax.set_xlim(x[0], x[-1])
    ax.fill_between(x, values.min(axis=0), values.max(axis=0), color=MINT, alpha=.32)
    ax.plot(x, values.mean(axis=0), color=MINT, lw=2.4)
    fig.text(.269, .038, "Training images", color=DIM, size=12, ha="center")
    return ax


def population(growth):
    study = read(growth / "summary.json")
    runs = [growth / "guided" / f"seed_{seed}" for seed in study["seeds"]]
    records = [read(run / "score.json") for run in runs]
    events = [row["progress"]["events"] for row in records]
    positions = [e["position"] for e in events[0]]
    if any([e["position"] for e in run] != positions for run in events):
        raise ValueError("Growth checkpoints differ between runs")
    starts = {row["metrics"]["capacity"] - row["metrics"]["added"] for row in records}
    if len(starts) != 1:
        raise ValueError("Expected the same initial population")
    start = starts.pop()
    end = study["completed"]
    ticks = [0, *positions, end]
    counts = np.cumsum([[start, *(e["added"] for e in run)] for run in events], axis=1)
    final = counts[:, -1]
    if final.tolist() != study["arms"]["guided"]["metrics"]["capacity"]:
        raise ValueError("Growth events disagree with the summary")

    fig = Figure(figsize=(13, 3.65), facecolor=BG)
    fig.text(.035, .865, f"Growth from {start} to {min(final)}–{max(final)} pairs",
             size=17, weight="bold", color=INK)
    # A pair is present only after its birth. Keep each block horizontal.
    ax = left_panel(fig, np.repeat(ticks, 2)[1:-1], np.repeat(counts, 2, axis=1), ticks)
    ax.set_ylim(start - 3, max(final) + 6)
    ax.set_yticks(range(start, max(final) + 6, 10))
    ax.text(.96, .355, f"Mean and range across {len(runs)} runs", color=DIM, size=11,
            transform=ax.transAxes, ha="right")
    ax.text(.96, .14, "1 pair = 1 excitatory + 1 inhibitory cell", color=DIM, size=11,
            transform=ax.transAxes, ha="right")

    number = min(4, events[0][0]["added"])
    fig.text(.535, .865, f"First {number} new excitatory cells", size=17, weight="bold", color=INK)
    panels = fig.add_gridspec(2, number, left=.655, right=.965, top=.775, bottom=.185,
                              hspace=.06, wspace=.06)
    for i, point in enumerate((positions[0], end)):
        with np.load(runs[0] / f"sample_{point:09d}" / "arrays.npz") as data:
            fields = data["weights"][:, start:start + number].T.reshape(number, 28, 28)
        for j, field in enumerate(fields):
            panel = fig.add_subplot(panels[i, j])
            panel.imshow(field, vmin=0, vmax=1, cmap="magma", interpolation="nearest")
            panel.set_axis_off()
            if j == 0:
                panel.text(-.16, .5, f"{point:,} images", color=INK, size=12,
                           va="center", ha="right", transform=panel.transAxes)
    fig.text(.81, .038, f"Input weights   ·   Seed {study['seeds'][0]}", ha="center", color=DIM, size=12)
    return fig


def learning(curve, ten, twenty, holdout, thirty):
    early, middle, late, labels, last = [read(folder / "summary.json")
                                         for folder in (curve, ten, twenty, holdout, thirty)]
    if any(r["seeds"] != early["seeds"] for r in (middle, late, labels, last)):
        raise ValueError("Network seeds differ between studies")
    points = {}
    for study in (early, middle, late):
        for key, row in study["points"].items():
            if int(key) in points and row["per_seed"] != points[int(key)]:
                raise ValueError("Discontinuous learning curve")
            points[int(key)] = row["per_seed"]
    if labels["budgets"] != [1000, 5000] or labels["per_seed"][1] != last["points"]["20000"]["per_seed"]:
        raise ValueError("The continuation baseline differs from the calibration study")

    fig = Figure(figsize=(13, 4.5), facecolor=BG)
    fig.text(.035, .89, "Accuracy with 1,000 calibration labels", size=16, weight="bold", color=INK)
    fig.text(.035, .815, "1,000 validation images   ·   Mean and range across runs", size=11, color=DIM)
    x = sorted(points)
    values = np.array([points[t] for t in x]).T
    ax = left_panel(fig, x, values, [1000, 5000, 10000, 15000, 20000])
    ax.set_ylim(.595, .92)
    ax.set_yticks([.6, .7, .8, .9])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.scatter(x, values.mean(axis=0), color=MINT, s=22, zorder=3, clip_on=False)
    for i, ha, offset in [(0, "left", (10, -2)), (-1, "right", (0, -23))]:
        mean = values[:, i].mean()
        ax.annotate(f"{mean:.2%}", (x[i], mean), xytext=offset, textcoords="offset points",
                    color=MINT, size=12, ha=ha, weight="bold")

    fig.text(.53, .89, "More labels or more training?", size=16, weight="bold", color=INK)
    fig.text(.53, .815, "Separate set of 5,000 validation images", size=11, color=DIM)
    for pos, label in ((.53, "Images"), (.627, "Labels"), (.73, "Individual runs"), (.90, "Mean")):
        fig.text(pos, .69, label, size=11, color=DIM, weight="bold")
    right = fig.add_axes([.73, .205, .145, .44], facecolor=BG)
    right.spines[:].set_visible(False)
    right.set_yticks([])
    right.set_ylim(3.5, -.5)
    right.set_xlim(.85, .89)
    right.set_xticks([.85, .87, .89])
    right.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    right.tick_params(colors=DIM, length=0, pad=8, labelsize=11)
    right.grid(axis="x", color=GRID, lw=.8)
    rows = [(20000, 1000, labels["per_seed"][0])]
    rows += [(int(t), 5000, last["points"][t]["per_seed"]) for t in ("20000", "25000", "30000")]
    for j, (n, budget, runs) in enumerate(rows):
        color = GOLD if j == 0 else BLUE
        right.plot([min(runs), max(runs)], [j, j], color=color, lw=1.5)
        right.scatter(runs, [j] * len(runs), edgecolor=color, facecolor=BG, s=40, zorder=3)
        y = right.get_position().y1 - (j + .5) * right.get_position().height / len(rows)
        fig.text(.53, y, f"{n:,}", color=INK, size=12, va="center")
        fig.text(.627, y, f"{budget:,}", color=color, size=12, va="center")
        fig.text(.90, y, f"{np.mean(runs):.2%}", color=INK, size=12, weight="bold", va="center")
    fig.text(.53, .038, "Same weights in the first two rows", color=DIM, size=12)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plot", choices=["population", "learning"])
    for name, folder in (("growth", "growth"), ("curve", "curve"), ("ten", "10k"),
                         ("twenty", "20k"), ("holdout", "labels/holdout"), ("thirty", "30k")):
        parser.add_argument("--" + name, type=Path, default=Path("results/lif-" + folder))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    figure = (population(args.growth) if args.plot == "population" else
              learning(args.curve, args.ten, args.twenty, args.holdout, args.thirty))
    figure.savefig(args.output or Path(__file__).with_name(f"mnist-{args.plot}.png"), dpi=140)
