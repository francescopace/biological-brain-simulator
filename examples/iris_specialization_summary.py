"""Audit paired Iris folds and pool spike-only predictions, one per flower."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_iris

from examples import iris_benchmark as iris
from examples.iris_growth import BLOCK
from examples.iris_growth_summary import _correct
from examples.iris_specialization import ARMS, BIRTH, FOLDS, SPLIT_SEED, assignments, split
from examples.training_checkpoint import load_training_checkpoint


def _protocol(raw, protocol, fold):
    train, val, test = split(fold)
    if ((len(train), len(val), len(test)) != (96, 24, 30)
            or sorted(np.concatenate((train, val, test))) != list(range(len(raw.data)))):
        raise ValueError(f"Overlapping or missing rows in fold {fold}")
    expected = {"fold": fold, "seed": SPLIT_SEED + 1 + fold, "train_ids": train.tolist(),
                "validation_ids": val.tolist(), "test_ids": test.tolist(),
                "normalization_lo": raw.data[train].min(axis=0).tolist(),
                "normalization_hi": raw.data[train].max(axis=0).tolist()}
    shared = protocol.copy()
    if any(shared.pop(k, None) != v for k, v in expected.items()):
        raise ValueError(f"Incorrect fold, split or normalization in fold {fold}")
    if not all(shared.get(k) for k in ("source_sha256", "numpy", "torch", "sklearn")):
        raise ValueError(f"Incomplete protocol in fold {fold}")
    return shared, val, test


def _selected(record, val_y, test_y):
    epochs = record["epochs"]
    if [r["epoch"] for r in epochs] != list(range(BIRTH + 1, iris.EPOCHS + 1)):
        raise ValueError("Incomplete post-birth history")
    scores = [float(_correct(r["validation"], val_y).mean()) for r in epochs]
    best = epochs[scores.index(max(scores))]["epoch"]
    if record["best_epoch"] != best:
        raise ValueError("Expected first best post-birth validation epoch")
    _correct(record["test"], test_y)
    return np.asarray(record["test"]["spike_predictions"], dtype=int), {
        "selected_epoch": best, "selected_validation_accuracy": max(scores),
        "terminal_validation_accuracy": scores[-1],
    }


def _metrics(y, pred):
    matrix = np.zeros((3, 4), dtype=int)
    np.add.at(matrix, (y, np.where(pred < 0, 3, pred)), 1)
    return {"test_correct": int((pred == y).sum()), "test_accuracy": float((pred == y).mean()),
            "silent_samples": int((pred < 0).sum()), "confusion": matrix.tolist()}


def _contrast(y, focused, reference):
    a, b = focused == y, reference == y
    corrected, regressed = int((a & ~b).sum()), int((b & ~a).sum())
    return {"corrected": corrected, "regressed": regressed,
            "gain_pp": 100 * (corrected - regressed) / len(y)}


def _replay(folder, study, arm, raw):
    """Verify selection and measure the class preference of the added cells."""
    protocol = study["protocol"]
    record = study["arms"][arm]
    saved, cursor = load_training_checkpoint(folder / arm, protocol)
    if (cursor["selected_by"] != "validation" or cursor["arm"] != arm
            or cursor["completed_epochs"] != record["best_epoch"]
            or saved.regions["cortex"].n_neurons != (BLOCK if arm == "fixed" else 2 * BLOCK)):
        raise ValueError("Wrong specialization checkpoint")
    val = protocol["validation_ids"]
    X = iris.place_field_encode(iris.normalize_features(raw.data[val], np.array(protocol["normalization_lo"]),
                                                       np.array(protocol["normalization_hi"])))
    model = iris.inference_brain(saved)
    cortex = model.regions["cortex"]
    spikes, motor = [], []
    for row in X:
        iris.reset_independent_state(model)
        before = cortex.total_spikes.clone()
        counts, _ = iris.present(model, row)
        spikes.append((cortex.total_spikes - before).cpu().numpy())
        motor.append(counts * iris.TEST_REPEATS)
    selected = record["epochs"][record["best_epoch"] - BIRTH - 1]
    if not np.array_equal(motor, selected["validation"]["counts"]):
        raise ValueError("Selected validation spike counts did not reproduce")
    if arm == "fixed":
        return {"validation_reproduced": True}
    probe = study["probe"]
    labels = raw.target[protocol["train_ids"]]
    pairs = assignments(model, np.array(probe["input_counts"]), np.array(probe["motor_counts"]),
                        labels, protocol["seed"] + 1000)
    if pairs != probe["pairs"]:
        raise ValueError("Training spike counts do not reproduce the assignments")
    by_class = np.array([np.mean(np.asarray(spikes)[raw.target[val] == c], axis=0) for c in range(3)])
    # Each control cell uses the same class pair as its focused counterpart.
    margins = []
    for pair in pairs:
        target, rival = labels[pair["focused"]]
        cell = pair["cell"]
        margins.append(float(by_class[target, cell] - by_class[rival, cell]))
    return {"validation_reproduced": True, "validation_spike_margins": margins}


def summarize(root, *, verify_checkpoints=False):
    raw = load_iris()
    y = raw.target
    pooled = {arm: np.empty(len(y), dtype=int) for arm in (*ARMS, "logistic")}
    runs = {arm: [] for arm in pooled}
    protocol, folds, hashes = None, [], []
    for fold in range(FOLDS):
        data = (Path(root) / f"fold-{fold}" / "summary.json").read_bytes()
        study = json.loads(data)
        if not study["complete"] or set(study["arms"]) != set(ARMS):
            raise ValueError(f"Incomplete study in fold {fold}")
        common, val, test = _protocol(raw, study["protocol"], fold)
        if protocol is not None and protocol != common:
            raise ValueError(f"Different protocol or source hashes in fold {fold}")
        protocol = common
        folds.append(test)
        hashes.append(hashlib.sha256(data).hexdigest())
        baseline = np.asarray(study["baseline_predictions"])
        if baseline.shape != test.shape or baseline.dtype.kind not in "iu" or not np.isin(baseline, [0, 1, 2]).all():
            raise ValueError(f"Invalid logistic predictions in fold {fold}")
        for arm in pooled:
            pred, selection = baseline, {}
            if arm != "logistic":
                pred, selection = _selected(study["arms"][arm], y[val], y[test])
                if verify_checkpoints:
                    selection.update(_replay(Path(root) / f"fold-{fold}", study, arm, raw))
            pooled[arm][test] = pred
            runs[arm].append({"fold": fold, **selection, **_metrics(y[test], pred)})
    if sorted(np.concatenate(folds)) != list(range(len(y))):
        raise ValueError("Every Iris row must be tested exactly once")
    result = {
        "complete": True, "protocol": protocol, "fold_sha256": hashes,
        "test_presentations": len(y), "distinct_test_flowers": len(y),
        "confusion_rows": raw.target_names.tolist(), "confusion_columns": [*raw.target_names.tolist(), "silent"],
        "arms": {arm: {"runs": runs[arm], **_metrics(y, pred)} for arm, pred in pooled.items()},
    }
    for arm in ("uniform", "random", "fixed", "logistic"):
        a, b = pooled["focused"], pooled[arm]
        result[f"focused_minus_{arm}"] = {
            **_contrast(y, a, b),
            "by_fold": [{"fold": i, **_contrast(y[t], a[t], b[t])} for i, t in enumerate(folds)],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-checkpoints", action="store_true",
                        help="Replay validation and measure per-cell spike differences")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    report = json.dumps(summarize(args.root, verify_checkpoints=args.verify_checkpoints),
                        indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(report + "\n")


if __name__ == "__main__":
    main()
