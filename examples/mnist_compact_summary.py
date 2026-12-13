"""Reproduce the paired 200 versus 400 comparison from saved MNIST spikes."""

import argparse
from pathlib import Path

import numpy as np

from examples import mnist_power_curve as curve, mnist_power_law as pilot
from examples.mnist_compact import END, START
from examples.mnist_paper_reference import PowerLawConfig
from examples.mnist_power_curve_report import score_checkpoint
from examples.mnist_replication_summary import paired_effect
from examples.training_checkpoint import atomic_json


def _validate_pair(compact, reference):
    p, x, _ = compact
    r, y, digest = reference
    if (p["parents"][-1] != digest or p["seeds"] != r["seeds"] or p["eta"] != r["eta"]
            or p["milestones"] != [END] or r["milestones"][-1] != END):
        raise ValueError("Unrelated reference or mismatched seeds, learning rate or endpoint")
    for part in ("train", "validation"):
        for field in ("X", "ids", "y"):
            key = f"{part}_{field}"
            if len(x[key]) != START or not np.array_equal(x[key], y[key]):
                raise ValueError("Mismatched calibration or validation data")


def _replay(folder, study, width):
    plan, rows, digest = study
    correct, runs = [], []
    for seed in plan["seeds"]:
        checkpoint = curve.sample_path(folder, seed, END)
        config = pilot.read(checkpoint / "metadata.json")["config"]
        if config != PowerLawConfig(n_exc=width, power_eta=plan["eta"]).state_config():
            raise ValueError("Unexpected width or learning rule")
        row = score_checkpoint(folder, plan, rows, digest, seed, END, verify=True)
        with np.load(checkpoint / "responses.npz") as responses:
            for subset, source in (("readout", "train"), ("validation", "validation")):
                for field in ("ids", "y"):
                    if not np.array_equal(responses[f"{subset}_{field}"], rows[f"{source}_{field}"]):
                        raise ValueError("Mismatched cached row IDs or labels")
        result = row["results"]["budgets"][str(START)]
        predictions = np.asarray(result["predictions"])
        correct.append(predictions == rows["validation_y"])
        runs.append(dict(seed=seed, state=row["state"], cache_sha256=row["results"]["cache_sha256"],
                         accuracy=result["accuracy"], attempts=row["progress"]["attempts"],
                         silent=int(np.sum(predictions == -1)), unassigned=result["unassigned"]))
    hits = np.stack(correct)
    stats = dict(runs=runs, mean_accuracy=float(hits.mean()),
                 pair_attempts=sum(width * run["attempts"] for run in runs),
                 per_digit=[float(hits[:, rows["validation_y"] == i].mean()) for i in range(10)])
    return hits, stats


def summarize(output, reference):
    small, large = curve.load_plan(output), curve.load_plan(reference)
    _validate_pair(small, large)
    current, a = _replay(output, small, 200)
    control, b = _replay(reference, large, 400)
    comparison = paired_effect(current.astype(int) - control, small[1]["validation_y"])
    return dict(complete=True, plan_sha256=small[2], reference_sha256=large[2],
                report_sha256=pilot.sha(Path(__file__)), fixed200=a, fixed400=b,
                paired=comparison, pair_attempt_reduction=1 - a["pair_attempts"] / b["pair_attempts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.output, args.reference)
    atomic_json(args.output / "summary.json", result)
    print(result["fixed200"]["mean_accuracy"], result["fixed400"]["mean_accuracy"], result["paired"])
