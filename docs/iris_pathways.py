"""Draw the validation interventions on the calibrated adaptive Iris models."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrowPatch


BG, INK, DIM, GRID = "#101722", "#f4f8fc", "#b4c6da", "#324359"
DIRECT, CORTEX, OFF = "#58e5c1", "#ffba76", "#ff9292"


def validation_counts(summary):
    """Pair the unmodified validation responses with each temporary intervention."""
    data = json.loads(summary.read_text())
    locked = summary.with_name("selection.json").read_bytes()
    if not data["complete"] or hashlib.sha256(locked).hexdigest() != data["selection_sha256"]:
        raise ValueError("Expected complete scores and the matching selection.json")

    totals = {key: Counter() for key in ("both", "cortex", "input")}
    seen = set()
    for plan, score in zip(json.loads(locked)["plans"], data["scores"], strict=True):
        protocol = plan["protocol"]
        fold = protocol["fold"]
        if (fold, protocol["start"]) != (score["fold"], score["start"]):
            raise ValueError("Mismatched fold or starting population")
        if protocol["start"] != 10:
            continue
        if fold in seen or len(protocol["dataset"]["validation_ids"]) != 24:
            raise ValueError("Expected one adaptive model and 24 validation trials per fold")
        seen.add(fold)
        arm = plan["arms"]["adaptive"]
        epoch = arm["selected"]["weighted"]
        base = next(e["weighted"] for e in arm["epochs"] if e["epoch"] == epoch)
        totals["both"].update(correct=round(24 * base["spike_accuracy"]), silent=base["silent_samples"])
        muted = score["adaptive"]["weighted"]["muted_validation"]
        for key in ("cortex", "input"):
            totals[key].update(muted[key])
    if seen != set(range(5)):
        raise ValueError("Expected all five adaptive folds")
    return totals


def render(summary, output):
    totals = validation_counts(summary)
    fig = Figure(figsize=(13, 4.8), facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 13), ylim=(0, 4.8))
    ax.set_axis_off()

    def label(x, y, value, size=12, color=DIM, bold=False, align="center"):
        ax.text(x, y, value, color=color, size=size, ha=align, va="center",
                weight="bold" if bold else "normal")

    def path(a, b, color, muted=False):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=15,
                                     color=DIM if muted else color, lw=2,
                                     linestyle="--" if muted else "-", shrinkA=12, shrinkB=12))
        if muted:
            ax.plot((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, marker="X", markersize=15,
                    color=OFF, markeredgecolor=BG, markeredgewidth=1.5)

    label(.5, 4.39, "Iris   /   Which path drives the prediction?", 19, INK, True, "left")
    label(.5, 3.96, "Calibrated adaptive network   ·   Five folds of 24 validation trials   ·   "
          "I switched off one connection group at a time after training.", 11, align="left")
    for x in (4.44, 8.56):
        ax.plot([x, x], [.36, 3.55], color=GRID, lw=1)
    for x, key, title in ((2.38, "both", "Both paths"), (6.5, "cortex", "Direct path only"),
                          (10.62, "input", "Cortical path only")):
        label(x, 3.39, title, 14, INK, True)
        sensory, cortex, motor = (x - 1.24, 1.84), (x, 2.56), (x + 1.24, 1.84)
        path(sensory, cortex, CORTEX)
        path(cortex, motor, CORTEX, key == "cortex")
        path(sensory, motor, DIRECT, key == "input")
        for node, color, name, offset in ((sensory, DIRECT, "Input", -.32),
                                          (cortex, CORTEX, "Cortex", .28),
                                          (motor, INK, "Output", -.32)):
            ax.add_patch(Circle(node, .105, facecolor=color))
            label(node[0], node[1] + offset, name, 11)
        counts = totals[key]
        label(x, .92, f'{counts["correct"]} / 120 correct', 17, INK, True)
        label(x, .45, f'{counts["silent"]} silent trials', 12, OFF if counts["silent"] else DIM)
    fig.savefig(output, dpi=145)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("iris-pathways.png"))
    render(**vars(parser.parse_args()))
