"""Check the two fixed endpoints of a curve extension on previously unused rows."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from examples import mnist_power_curve as curve, mnist_power_law as pilot
from examples.mnist_paper_fresh_evaluation import class_predictions, fresh_ids
from examples.mnist_power_curve_report import score_checkpoint
from examples.mnist_power_readout import _digest, _responses
from examples.mnist_replication_summary import paired_effect
from examples.training_checkpoint import atomic_json


def cohort(data, *, per_class, split_seed):
    raw = pilot.fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff",
                             data_home=str(pilot.ROOT / ".sklearn_data"))
    x, y = raw.data[:60000], np.asarray(raw.target[:60000], dtype=np.int64)
    for part in ("train", "validation", "extra"):
        ids = data[part + "_ids"]
        if not np.array_equal(x[ids], data[part + "_X"]) or not np.array_equal(y[ids], data[part + "_y"]):
            raise ValueError("MNIST rows changed since training")
    blocked = np.concatenate([data[k + "_ids"] for k in ("train", "validation", "extra", "excluded")])
    ids, _ = fresh_ids(x, y, blocked.tolist(), per_class=per_class, seed=split_seed)
    return np.asarray(x[ids], dtype=np.float64), y[ids], np.asarray(ids)


def run(source, extension, output, *, per_class=100, split_seed=20261218, workers=1, baseline_only=False):
    previous = curve.load_plan(source)
    current = curve.load_plan(extension)
    plan, data, digest = current
    start, end = plan["start"], plan["milestones"][-1]
    if (previous[2] != plan["parent_sha256"] or start != previous[0]["milestones"][-1]
            or any(not np.array_equal(data["train_" + k], previous[1]["train_" + k])
                   for k in ("ids", "X", "y"))):
        raise ValueError("Expected consecutive studies with fixed calibration")
    images, labels, ids = cohort(data, per_class=per_class, split_seed=split_seed)
    manifest = {"extension": digest, "checkpoints": [start, end], "seeds": plan["seeds"],
                "split_seed": split_seed, "per_class": per_class, "ids": ids.tolist(),
                "cohort_sha256": _digest(images, labels, ids), "script_sha256": pilot.sha(Path(__file__))}
    if output.exists():
        if pilot.read(output / "plan.json") != manifest:
            raise ValueError("Confirmation study changed")
    else:
        output.mkdir(parents=True)
        atomic_json(output / "plan.json", manifest)

    def evaluate(item):
        n, seed = item
        folder, parent = (source, previous) if n == start else (extension, current)
        row = score_checkpoint(folder, *parent, seed, n, verify=True)
        model, _ = curve.restore(folder, parent[0], parent[2], seed, n)
        if n == start and row["state"] != plan["baseline"][str(seed)]["state"]:
            raise ValueError("Initial state changed")
        assignment = row["results"]["budgets"][str(len(data["train_ids"]))]["assignments"]
        cache = output / f"seed_{seed}_{n}.npz"
        identity = {"state_sha256": row["state"], "seed": seed + 100000,
                    "cohort_sha256": manifest["cohort_sha256"]}
        responses = _responses(model, cache, identity, {"fresh": (images, labels, ids)})
        pred = class_predictions(responses["fresh_spikes"], assignment)
        print(n, seed, float(np.mean(pred == labels)), flush=True)
        return pred

    checkpoints = [start] if baseline_only else [start, end]
    jobs = [(n, seed) for n in checkpoints for seed in plan["seeds"]]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        predictions = np.asarray(list(pool.map(evaluate, jobs))).reshape(len(checkpoints), len(plan["seeds"]), -1)
    if baseline_only:
        return
    hits = predictions == labels
    report = {"plan_sha256": pilot.sha(output / "plan.json"), "mean_accuracy": hits.mean((1, 2)).tolist(),
              "per_seed": hits.mean(axis=2).tolist(), "predictions": predictions.tolist(),
              "final_minus_initial": paired_effect(hits[1].astype(int) - hits[0], labels)}
    atomic_json(output / "summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "extension", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--baseline-only", action="store_true", help="Cache the starting models' responses first")
    run(**vars(parser.parse_args()))
