"""Audit matched Iris runs and compare adaptive growth with scheduled growth."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from examples.iris_benchmark import evaluate, evaluation_payload, normalize_features, place_field_encode
from examples.iris_growth import BLOCK, CAPACITY, MIN_ERRORS, MIN_RESPONSES, MODES, PROBE_PER_CLASS, SCHEDULE
from examples.iris_inference_check import encoded_partition
from examples.training_checkpoint import array_digest, load_training_checkpoint


SEEDS = (404, 405, 406)


def _split(raw, seed):
    pool, test = train_test_split(np.arange(len(raw.data)), test_size=.2,
                                  random_state=seed, stratify=raw.target)
    train, val = train_test_split(pool, test_size=.2, random_state=seed + 1,
                                  stratify=raw.target[pool])
    lo, hi = raw.data[train].min(axis=0), raw.data[train].max(axis=0)
    dataset = {"normalization_lo": lo.tolist(), "normalization_hi": hi.tolist()}
    seen = set()
    for name, ids in (("train", train), ("validation", val), ("test", test)):
        features = set(map(tuple, raw.data[ids]))
        if seen & features:
            raise ValueError(f"Seed {seed} repeats Iris features across partitions")
        seen.update(features)
        encoded = place_field_encode(normalize_features(raw.data[ids], lo, hi))
        dataset[name + "_ids"] = ids.tolist()
        dataset[name + "_sha256"] = array_digest(encoded, raw.target[ids])
    return dataset, raw.target[val], raw.target[test]


def _correct(evaluation, labels):
    counts = np.asarray(evaluation["counts"])
    if counts.shape != (len(labels), 3) or counts.dtype.kind not in "iu" or (counts < 0).any():
        raise ValueError("Invalid motor spike counts")
    predictions = np.where(counts.max(axis=1) > 0, counts.argmax(axis=1), -1)
    correct = predictions == labels
    if (predictions.tolist() != evaluation["spike_predictions"]
            or int((predictions == -1).sum()) != evaluation["silent_samples"]
            or float(correct.mean()) != evaluation["spike_accuracy"]):
        raise ValueError("Spike-only evaluation disagrees with motor counts")
    return correct


def _trigger(probe, train_y, deadline):
    indices = np.concatenate([np.flatnonzero(train_y == c)[:PROBE_PER_CLASS] for c in range(3)])
    if not probe or probe["train_indices"] != indices.tolist():
        raise ValueError("Unexpected adaptive training probe")
    pred = np.asarray(probe["predictions"])
    if pred.shape != indices.shape or not np.isin(pred, [-1, 0, 1, 2]).all():
        raise ValueError("Invalid probe predictions")
    responses = int((pred >= 0).sum())
    errors = int(((pred >= 0) & (pred != train_y[indices])).sum())
    if (responses, errors) != (probe["responded"], probe["errors"]):
        raise ValueError("Probe counts disagree with predictions")
    if responses >= MIN_RESPONSES and errors >= MIN_ERRORS:
        return "errors"
    return "deadline" if deadline else None


def _growth(arm, epochs, best, train_y):
    # Size counts cortical cells on the active pathway. The off arm has zero drive.
    if arm == "off":
        if any("cortex" in row for row in epochs):
            raise ValueError("Unexpected cortex history in the off arm")
        return 0, [], []
    size = CAPACITY if arm == "large" else BLOCK
    births, reasons = [], []
    for row in epochs:
        epoch, cortex = row["epoch"], row["cortex"]
        midpoint = SCHEDULE[len(births)] if len(births) < len(SCHEDULE) else None
        reason = "scheduled" if arm == "scheduled" and epoch == midpoint else None
        if arm == "adaptive" and midpoint is not None and abs(epoch - midpoint) <= 1:
            reason = _trigger(cortex["probe"], train_y, epoch == midpoint + 1)
        elif cortex["probe"] is not None:
            raise ValueError("Unexpected training probe outside an adaptive window")
        next_size = size + BLOCK if reason else size
        if (cortex["size"], cortex["next_size"], cortex["reason"]) != (size, next_size, reason):
            raise ValueError("Inconsistent cortex growth")
        if reason:
            births.append(epoch)
            reasons.append(reason)
            size = next_size
    if arm in ("adaptive", "scheduled") and size != CAPACITY:
        raise ValueError("Incomplete growth schedule")
    return epochs[best - 1]["cortex"]["size"], births, reasons


def _check_selected(folder, study, size):
    """Replay validation and isolate the motor drive from the additional cells."""
    protocol = {k: study[k] for k in ("config", "source_sha256", "dataset")}
    model, cursor = load_training_checkpoint(folder / "checkpoints/selected", protocol)
    best = study["best_epoch"]
    if cursor["selected_by"] != "validation" or cursor["completed_epochs"] != best:
        raise ValueError("Wrong validation checkpoint")
    projection = model.get_projection("cortex", "motor")
    if (model.regions["cortex"].n_neurons != (size or CAPACITY)
            or projection.plasticity_enabled != bool(size)):
        raise ValueError("Checkpoint does not match the selected cortex")
    X, y = encoded_partition(study, "validation")
    full = evaluate(model, X, y)
    if evaluation_payload(full) != study["epochs"][best - 1]["validation"]:
        raise ValueError("Validation replay differs from the saved responses")
    result = {"validation_reproduced": True}
    if study["config"]["CORTEX_MODE"] in ("adaptive", "scheduled") and size > BLOCK:
        n = projection.n_synapses
        projection.syn_weight[:n][projection.syn_pre[:n] >= BLOCK] = 0
        muted = evaluate(model, X, y)
        result["muted_new_outputs"] = {
            "validation_accuracy": muted.spike_accuracy,
            "changed_predictions": int(np.sum(muted.spike_predictions != full.spike_predictions)),
            "changed_counts": int(np.sum(np.any(muted.counts != full.counts, axis=1))),
        }
    return result


def summarize(root, seeds=SEEDS, *, verify_checkpoints=False):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Expected distinct seeds")
    raw = load_iris()
    protocol = None
    test_ids, comparisons = [], []
    runs = {arm: [] for arm in MODES}
    for seed in seeds:
        dataset, val_y, test_y = _split(raw, seed)
        test_ids.extend(dataset["test_ids"])
        correct = {}
        for arm in MODES:
            path = Path(root) / f"{arm}-{seed}" / "summary.json"
            data = path.read_bytes()
            study = json.loads(data)
            config = study["config"].copy()
            if (not study["complete"] or not study["source_unchanged"] or not study["source_sha256"]
                    or study["validation_only"] or study["final_partition"] != "test"
                    or config.pop("SEED") != seed or config.pop("CORTEX_MODE") != arm):
                raise ValueError(f"Invalid or incomplete study at {path}")
            signature = {key: study[key] for key in ("source_sha256", "inference", "torch", "numpy", "sklearn")}
            signature["config"] = config
            if protocol is None:
                protocol = signature
            if signature != protocol or study["dataset"] != dataset:
                raise ValueError(f"Protocol, source, split or preprocessing mismatch at {path}")
            epochs = study["epochs"]
            if [r["epoch"] for r in epochs] != list(range(1, config["EPOCHS"] + 1)):
                raise ValueError(f"Incomplete epoch history at {path}")
            scores = [float(_correct(r["validation"], val_y).mean()) for r in epochs]
            best = scores.index(max(scores)) + 1
            if study["best_epoch"] != best or study["best_validation_accuracy"] != max(scores):
                raise ValueError(f"Expected first best validation epoch at {path}")
            size, births, reasons = _growth(arm, epochs, best, raw.target[dataset["train_ids"]])
            correct[arm] = _correct(study["final"], test_y)
            runs[arm].append({
                "seed": seed, "selected_epoch": best, "selected_size": size,
                "births_after_epochs": births, "birth_reasons": reasons, "selected_validation_accuracy": max(scores),
                "terminal_validation_accuracy": scores[-1], "test_correct": int(correct[arm].sum()),
                "test_accuracy": float(correct[arm].mean()), "summary_sha256": hashlib.sha256(data).hexdigest(),
            })
            if verify_checkpoints:
                runs[arm][-1].update(_check_selected(path.parent, study, size))
        a, b = correct["adaptive"], correct["scheduled"]
        gained, lost = int((a & ~b).sum()), int((b & ~a).sum())
        comparisons.append({"seed": seed, "corrected": gained, "regressed": lost,
                            "gain_pp": 100 * (gained - lost) / len(test_y)})
    metrics = ("test_accuracy", "selected_size", "terminal_validation_accuracy")
    arms = {arm: {"runs": rows, **{"mean_" + key: mean(r[key] for r in rows) for key in metrics}}
            for arm, rows in runs.items()}
    return {
        "complete": True, "seeds": list(seeds), "protocol": protocol, "arms": arms,
        "test_presentations": len(test_ids), "distinct_test_flowers": len(set(test_ids)),
        "adaptive_minus_scheduled": {
            "by_seed": comparisons, "mean_gain_pp": mean(r["gain_pp"] for r in comparisons),
            "corrected": sum(r["corrected"] for r in comparisons),
            "regressed": sum(r["regressed"] for r in comparisons),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-checkpoints", action="store_true",
                        help="Replay validation and mute new cortical outputs on a copy")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output file")
    report = json.dumps(summarize(args.root, args.seeds, verify_checkpoints=args.verify_checkpoints),
                        indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(report + "\n")


if __name__ == "__main__":
    main()
