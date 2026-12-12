"""Measure learning at fixed label cost and compare checkpoints on the same images."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from examples import mnist_power_curve as curve, mnist_power_law as pilot
from examples.mnist_power_readout import evaluate
from examples.mnist_replication_summary import paired_effect
from examples.training_checkpoint import atomic_json


def score_checkpoint(output, plan, data, digest, seed, completed, *, verify=False):
    """Reuse only responses bound to this exact calibration set, cohort and model."""
    folder = curve.sample_path(output, seed, completed)
    model, progress = curve.restore(output, plan, digest, seed, completed)
    cache = folder / "responses.npz"
    path = folder / "score.json"
    existing = pilot.read(path) if path.exists() else None
    if verify and existing is None:
        raise ValueError(f"Missing score for {seed} at {completed}")
    if existing is not None and (not cache.exists() or pilot.sha(cache) != existing["results"]["cache_sha256"]):
        raise ValueError("Changed spike cache")
    # evaluate() uses only train_* and validation_*. No additional label enters the readout.
    budget = len(data["train_ids"])
    result = evaluate(model, data, [budget // 10], seed=seed, cache=cache)
    row = {"progress": progress, "state": model.state_digest(), "results": result,
           "active": int(np.count_nonzero(model.last_post > 0)),
           "saturated": int(np.count_nonzero(model.weights >= model.config.weight_max))}
    if existing is None:
        atomic_json(path, row)
    elif row != existing:
        raise ValueError("Stored predictions or checkpoint changed")
    scores = result["budgets"][str(budget)]
    if not verify:
        print(seed, completed, scores["accuracy"], "unassigned", scores["unassigned"], flush=True)
    return row


def score(output, *, workers=1, completed=None):
    plan, data, digest = curve.load_plan(output)
    if completed is not None and completed not in plan["milestones"]:
        raise ValueError("Unknown curve checkpoint")
    points = plan["milestones"] if completed is None else [completed]
    jobs = [(s, n) for n in points for s in plan["seeds"]]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda job: score_checkpoint(output, plan, data, digest, *job), jobs))


def summarize(output):
    plan, data, digest = curve.load_plan(output)
    labels = data["validation_y"]
    seeds = plan["seeds"]
    budget = str(len(data["train_ids"]))
    predictions = np.asarray([plan["baseline"][str(s)]["predictions"] for s in seeds])
    base = predictions == labels
    records = {}
    for completed in [plan["start"], *plan["milestones"]]:
        if completed != plan["start"]:
            rows = [score_checkpoint(output, plan, data, digest, seed, completed, verify=True) for seed in seeds]
            predictions = np.asarray([row["results"]["budgets"][budget]["predictions"] for row in rows])
        correct = predictions == labels
        # The last column collects abstentions (-1). Each row sums over all seeds.
        confusion = np.zeros((10, 11), dtype=int)
        np.add.at(confusion, (np.broadcast_to(labels, predictions.shape), predictions), 1)
        item = {"mean_accuracy": float(correct.mean()), "per_seed": correct.mean(axis=1).tolist(),
                "per_digit": (confusion.diagonal() / confusion.sum(axis=1)).tolist(),
                "confusion": confusion.tolist()}
        if completed != plan["start"]:
            item["minus_start"] = paired_effect(correct.astype(int) - base, labels)
            item["attempts"] = [row["progress"]["attempts"] for row in rows]
            item["unassigned"] = [row["results"]["budgets"][budget]["unassigned"] for row in rows]
        print(completed, item["mean_accuracy"], item["per_seed"])
        records[str(completed)] = item
    report = {"plan_sha256": digest, "report_sha256": pilot.sha(Path(__file__)),
              "seeds": seeds, "primary": plan["primary"], "points": records}
    atomic_json(output / "summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    worker = modes.add_parser("score")
    worker.add_argument("--workers", type=int, default=1)
    worker.add_argument("--completed", type=int)
    for mode in (worker, modes.add_parser("summarize")):
        mode.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    (score if args.pop("mode") == "score" else summarize)(**args)
