"""Compare two nested calibration budgets on the same frozen LIF models.

The first curve supplies the additional labelled training rows. Its successor
defines the reserved confirmation cohort. Both budgets use exactly the same
spikes on the final models for every shared row.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from examples import lif_frozen
from examples import mnist_power_curve as curve, mnist_power_law as pilot
from examples.mnist_paper_fresh_evaluation import class_predictions
from examples.mnist_paper_reference import class_average_predictions, frozen_responses
from examples.mnist_power_confirmation import cohort
from examples.mnist_power_curve_report import score_checkpoint
from examples.mnist_power_fast import _fingerprint, _verify
from examples.mnist_power_readout import _digest
from examples.mnist_replication_summary import paired_effect
from examples.training_checkpoint import atomic_json


def _inputs(first, second, current, confirmation):
    early, original, first_hash = curve.load_plan(first)
    parent, previous, second_hash = curve.load_plan(second)
    plan, data, digest = curve.load_plan(current)
    if (parent.get("parent_sha256") != first_hash or plan.get("parent_sha256") != second_hash
            or early["milestones"][-1] != parent["start"] or parent["milestones"][-1] != plan["start"]
            or early["seeds"] != parent["seeds"] or parent["seeds"] != plan["seeds"]):
        raise ValueError("Expected three consecutive training studies")
    for key in ("train", "validation"):
        for suffix in ("ids", "X", "y"):
            field = key + "_" + suffix
            if any(not np.array_equal(data[field], old[field]) for old in (original, previous)):
                raise ValueError("Original calibration or validation rows changed")
    reserved = pilot.read(confirmation / "plan.json")
    confirm_hash = pilot.sha(confirmation / "plan.json")
    if (confirm_hash != plan["confirmation_sha256"] or reserved["extension"] != second_hash
            or pilot.read(confirmation / "summary.json")["plan_sha256"] != confirm_hash):
        raise ValueError("Unrelated or changed confirmation plan")
    extra = tuple(original["extra_" + key] for key in ("X", "y", "ids"))
    budgets = [len(data["train_ids"]), len(data["train_ids"]) + len(extra[2])]
    for labels in (data["train_y"], extra[1]):
        if not len(labels) or not np.array_equal(np.bincount(labels, minlength=10), np.full(10, len(labels) // 10)):
            raise ValueError("Expected balanced training blocks")
    ids = np.concatenate((data["train_ids"], extra[2], data["validation_ids"], reserved["ids"]))
    if (budgets != [early["start"], parent["start"]] or len(np.unique(ids)) != len(ids)
            or ids.min() < 0 or ids.max() >= 60000 or not np.isin(extra[2], previous["excluded_ids"]).all()
            or not np.isin(np.r_[extra[2], reserved["ids"]], data["excluded_ids"]).all()):
        raise ValueError("Overlapping or invalid training and evaluation rows")
    held = cohort(previous, per_class=reserved["per_class"], split_seed=reserved["split_seed"])
    if not np.array_equal(held[2], reserved["ids"]) or _digest(*held) != reserved["cohort_sha256"]:
        raise ValueError("Confirmation cohort changed")
    manifest = dict(first_sha256=first_hash, second_sha256=second_hash, current_sha256=digest,
                    confirmation_sha256=confirm_hash, script_sha256=pilot.sha(Path(__file__)),
                    frozen=_fingerprint(), budgets=budgets, seeds=plan["seeds"], extra_sha256=_digest(*extra),
                    checkpoint=plan["milestones"][-1], primary="Expanded minus original validation accuracy")
    return plan, data, extra, held, manifest


def _responses(path, model, identity, extra, held):
    if not path.exists():
        arrays = dict(ids=extra[2], y=extra[1])
        for prefix, (x, _, ids) in (("", extra), ("confirmation_", held)):
            result = lif_frozen.frozen_responses(model, x, ids, seed=identity["seed"])
            spikes, _, attempts = result
            probe = np.unique([0, attempts.argmax()])
            reference = frozen_responses(model, x[probe], ids[probe], seed=identity["seed"])
            _verify(reference, [value[probe] for value in result])
            arrays[prefix + "spikes"] = spikes
            arrays[prefix + "attempts"] = attempts
        if model.state_digest() != identity["state_sha256"]:
            raise ValueError("Frozen inference changed the model")
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            staged = Path(temp) / path.name
            np.savez_compressed(staged, identity=json.dumps(identity), **arrays, arrays_sha256=_digest(*arrays.values()))
            os.link(staged, path)
    with np.load(path) as saved:
        keys = ("ids", "y", "spikes", "attempts", "confirmation_spikes", "confirmation_attempts")
        arrays = {key: saved[key] for key in keys}
        if (json.loads(str(saved["identity"])) != identity or str(saved["arrays_sha256"]) != _digest(*arrays.values())
                or not np.array_equal(arrays["ids"], extra[2]) or not np.array_equal(arrays["y"], extra[1])):
            raise ValueError("Changed response cache or model identity")
    return arrays


def _comparison(predictions, labels):
    # Budget × seed × image. Resample images with each seed kept together.
    pred = np.asarray(predictions).transpose(1, 0, 2)
    hits = pred == labels
    counts = np.zeros((2, 10, 11), dtype=int)
    for table, rows in zip(counts, pred):
        np.add.at(table, (np.broadcast_to(labels, rows.shape), rows), 1)
    return dict(mean_accuracy=hits.mean((1, 2)).tolist(), per_seed=hits.mean(2).tolist(),
                gain=paired_effect(hits[1].astype(int) - hits[0], labels),
                confusion=counts.tolist(), predictions=pred.tolist())


def run(first, second, current, confirmation, output, *, workers=1):
    plan, data, extra, held, manifest = _inputs(first, second, current, confirmation)
    plan_path, report_path = output / "plan.json", output / "summary.json"
    if plan_path.exists():
        if pilot.read(plan_path) != manifest:
            raise ValueError("Calibration study changed")
    else:
        atomic_json(plan_path, manifest)
    digest = pilot.sha(plan_path)
    budgets, seeds = manifest["budgets"], manifest["seeds"]
    previous = pilot.read(report_path) if report_path.exists() else None
    labels = np.r_[data["train_y"], extra[1]]

    def evaluate(seed):
        n = manifest["checkpoint"]
        row = score_checkpoint(current, plan, data, manifest["current_sha256"], seed, n, verify=True)
        original = row["results"]["budgets"][str(budgets[0])]
        model, _ = curve.restore(current, plan, manifest["current_sha256"], seed, n)
        path = output / f"seed_{seed}.npz"
        if previous and (not path.exists() or pilot.sha(path) != previous["cache_sha256"][str(seed)]):
            raise ValueError("Changed response cache")
        identity = dict(plan_sha256=digest, state_sha256=row["state"], seed=seed + 100000)
        new = _responses(path, model, identity, extra, held)
        with np.load(curve.sample_path(current, seed, n) / "responses.npz") as cached:
            train = np.vstack((cached["readout_spikes"], new["spikes"]))
            valid = cached["validation_spikes"]
        validation, confirmation_pred, assignments = [], [], []
        for k in budgets:
            pred, assigned, _ = class_average_predictions(train[:k], labels[:k], valid)
            validation.append(pred)
            assignments.append(assigned)
            confirmation_pred.append(class_predictions(new["confirmation_spikes"], assigned))
        if (not np.array_equal(assignments[0], original["assignments"])
                or not np.array_equal(validation[0], original["predictions"])):
            raise ValueError("Baseline predictions or assignments changed")
        print(seed, "changed assignments", np.count_nonzero(assignments[0] != assignments[1]), flush=True)
        return validation, confirmation_pred, assignments

    with ThreadPoolExecutor(max_workers=workers) as pool:
        validation, confirm, assignments = zip(*pool.map(evaluate, seeds))
    assigned = np.asarray(assignments)
    result = dict(plan_sha256=digest, seeds=seeds, budgets=budgets, assignments=assigned.tolist(),
                  changed_assignments=(assigned[:, 0] != assigned[:, 1]).sum(1).tolist(),
                  validation=_comparison(validation, data["validation_y"]), confirmation=_comparison(confirm, held[1]),
                  cache_sha256={str(s): pilot.sha(output / f"seed_{s}.npz") for s in seeds})
    if previous is None:
        atomic_json(report_path, result)
    elif previous != result:
        raise ValueError("Stored calibration results changed")
    for key in ("validation", "confirmation"):
        print(key, result[key]["mean_accuracy"], result[key]["gain"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "second", "current", "confirmation", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    run(**vars(parser.parse_args()))
