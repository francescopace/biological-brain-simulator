"""Spike-only digit assignment from nested subsets of a frozen LIF readout."""

import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from examples.mnist_paper_reference import class_average_predictions, frozen_responses


def _digest(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(str((array.shape, array.dtype.str)).encode())
        digest.update(np.ascontiguousarray(array))
    return digest.hexdigest()


def _responses(network, cache, identity, inputs):
    """Cache only the spikes and retry counts needed to score all label budgets."""
    if not cache.exists():
        arrays = {}
        for name, (images, labels, ids) in inputs.items():
            spikes, _, attempts = frozen_responses(network, images, ids, seed=identity["seed"])
            arrays.update({name + "_spikes": spikes, name + "_attempts": attempts,
                           name + "_ids": ids, name + "_y": labels})
        if network.state_digest() != identity["state_sha256"]:
            raise RuntimeError("Frozen inference changed the source network")
        cache.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache.parent) as folder:
            path = Path(folder) / "responses.npz"
            np.savez_compressed(path, identity=json.dumps(identity), **arrays,
                                arrays_sha256=_digest(*arrays.values()))
            path.replace(cache)
        return arrays

    with np.load(cache, allow_pickle=False) as saved:
        if json.loads(str(saved["identity"])) != identity:
            raise ValueError("Frozen readout cache identity mismatch")
        arrays = {f"{name}_{key}": saved[f"{name}_{key}"] for name in inputs
                  for key in ("spikes", "attempts", "ids", "y")}
        if str(saved["arrays_sha256"]) != _digest(*arrays.values()):
            raise ValueError("Frozen readout cache integrity mismatch")
    return arrays


def evaluate(network, data, per_class, *, seed, cache: Path):
    """Use the first k rows per digit in the supplied training order for each k."""
    budgets = list(per_class)
    if (not budgets or any(type(k) is not int or k < 1 for k in budgets)
            or budgets != sorted(set(budgets))):
        raise ValueError("Expected increasing positive label budgets per class")
    train, valid = [tuple(np.asarray(data[f"{name}_{key}"]) for key in ("X", "y", "ids"))
                    for name in ("train", "validation")]
    for images, labels, ids in (train, valid):
        if (images.shape != (len(ids), network.config.n_input) or not len(ids)
                or ids.ndim != 1 or ids.dtype.kind not in "iu" or labels.shape != ids.shape
                or labels.dtype.kind not in "iu" or not np.isin(labels, range(10)).all()):
            raise ValueError("Expected aligned MNIST images, digit labels and integer IDs")
    ids = np.concatenate((train[2], valid[2]))
    if np.unique(ids).size != ids.size or ids.min() < 0 or ids.max() >= 60000:
        raise ValueError("Expected disjoint, unique canonical training rows")
    rank = np.empty(len(train[1]), dtype=int)
    for digit in range(10):
        rows = np.flatnonzero(train[1] == digit)
        if len(rows) < budgets[-1]:
            raise ValueError(f"Insufficient training labels for digit {digit}")
        rank[rows] = np.arange(len(rows))
    selected = rank < budgets[-1]
    readout = tuple(a[selected] for a in train)
    identity = {"state_sha256": network.state_digest(), "seed": int(seed) + 100000,
                "data_sha256": _digest(*train, *valid), "per_class": budgets[-1]}
    arrays = _responses(network, cache, identity, {"readout": readout, "validation": valid})
    result = {"budgets": {}, "cache_sha256": hashlib.sha256(cache.read_bytes()).hexdigest(),
              "validation_mean_spikes": float(arrays["validation_spikes"].sum(1).mean()),
              "readout_extra_attempts": int((arrays["readout_attempts"] - 1).sum()),
              "validation_extra_attempts": int((arrays["validation_attempts"] - 1).sum())}
    for k in budgets:
        mask = rank[selected] < k
        spikes = arrays["readout_spikes"][mask]
        predictions, assignments, _ = class_average_predictions(
            spikes, readout[1][mask], arrays["validation_spikes"])
        result["budgets"][str(10 * k)] = {
            "accuracy": float(np.mean(predictions == valid[1])),
            "predictions": predictions.tolist(), "assignments": assignments.tolist(),
            "unassigned": int((assignments < 0).sum()),
            "low_support": int((np.count_nonzero(spikes, axis=0) <= 2).sum()),
        }
    return result
