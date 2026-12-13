"""Paired, spike-only comparisons from small synthetic Iris study records."""

import json
import sys

import numpy as np
import pytest
from sklearn.datasets import load_iris

import examples.iris_growth_summary as summary
from examples import iris_benchmark as iris
from examples.training_checkpoint import directory_digest, save_training_checkpoint


def _evaluation(y, errors=()):
    counts = np.eye(3, dtype=int)[y]
    counts[list(errors)] = 0
    predicted = np.where(counts.sum(axis=1), y, -1)
    return {"counts": counts.tolist(), "spike_predictions": predicted.tolist(),
            "silent_samples": len(errors), "spike_accuracy": float((predicted == y).mean())}


def _studies(root, seeds=(404,)):
    raw = load_iris()
    for seed in seeds:
        dataset, val_y, test_y = summary._split(raw, seed)
        train_y = raw.target[dataset["train_ids"]]
        indices = np.concatenate([np.flatnonzero(train_y == c)[:8] for c in range(3)]).tolist()
        for arm in summary.MODES:
            births = {"scheduled": [3, 7, 11], "adaptive": [2, 8, 10]}.get(arm, [])
            epochs = []
            size = 80 if arm == "large" else 20
            for epoch in range(1, 16):
                row = {"epoch": epoch, "validation": _evaluation(val_y, () if epoch in (3, 4) else (0,))}
                if arm != "off":
                    next_size = size + 20 * (epoch in births)
                    reason = "scheduled" if epoch in births else None
                    probe = None
                    if arm == "adaptive" and epoch in (2, 6, 7, 8, 10):
                        errors = epoch in (2, 10)
                        probe = {"train_indices": indices, "predictions": [0 if errors else -1] * 24,
                                 "responded": 24 if errors else 0, "errors": 16 if errors else 0}
                        reason = "errors" if errors else ("deadline" if epoch == 8 else None)
                    row["cortex"] = {"size": size, "next_size": next_size, "reason": reason, "probe": probe}
                    size = next_size
                epochs.append(row)
            errors = {"adaptive": (2,), "scheduled": (0, 1)}.get(arm, ())
            study = {"complete": True, "source_unchanged": True, "source_sha256": {"iris.py": "abc"},
                     "validation_only": False, "final_partition": "test", "inference": "independent",
                     "torch": "2", "numpy": "2", "sklearn": "1", "dataset": dataset,
                     "config": {"SEED": seed, "CORTEX_MODE": arm, "EPOCHS": 15},
                     "epochs": epochs, "best_epoch": 3, "best_validation_accuracy": 1.,
                     "final": _evaluation(test_y, errors)}
            folder = root / f"{arm}-{seed}"
            folder.mkdir()
            (folder / "summary.json").write_text(json.dumps(study))


def test_paired_summary_counts_silence_as_errors_and_preserves_output(tmp_path, monkeypatch):
    _studies(tmp_path, summary.SEEDS)
    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["summary", "--root", str(tmp_path), "--output", str(output)])
    summary.main()
    result = json.loads(output.read_text())
    assert (result["test_presentations"], result["distinct_test_flowers"]) == (90, 72)
    paired = result["adaptive_minus_scheduled"]
    assert (paired["corrected"], paired["regressed"]) == (6, 3)
    assert paired["mean_gain_pp"] == pytest.approx(100 / 30)
    arms = result["arms"]
    assert [arms[a]["mean_selected_size"] for a in summary.MODES] == [0, 20, 80, 20, 40]
    assert arms["adaptive"]["mean_test_accuracy"] == pytest.approx(29 / 30)
    assert arms["adaptive"]["mean_terminal_validation_accuracy"] == pytest.approx(23 / 24)
    assert arms["adaptive"]["runs"][0]["births_after_epochs"] == [2, 8, 10]
    assert arms["adaptive"]["runs"][0]["birth_reasons"] == ["errors", "deadline", "errors"]
    with pytest.raises(SystemExit):
        summary.main()
    assert json.loads(output.read_text()) == result


@pytest.mark.parametrize("field, value", [
    ("source_sha256", {"iris.py": "changed"}), ("complete", False), ("validation_only", True),
    ("config.CORTEX_MODE", "small"), ("config.SEED", 405), ("numpy", "1"),
    ("dataset.test_ids", list(range(30))), ("dataset.normalization_lo", [0] * 4),
    ("dataset.train_sha256", "wrong"), ("best_epoch", 4), ("final.spike_accuracy", 1.),
    ("final.silent_samples", 0), ("final.counts", [[0, 0, -1]] * 30),
    ("epochs.0.validation.spike_accuracy", 1.), ("epochs.1.cortex.next_size", 20),
    ("epochs.1.cortex.probe.errors", 0), ("epochs.1.cortex.probe.train_indices", [99] * 24),
    ("epochs.7.cortex.reason", "errors"),
])
def test_invalid_studies(tmp_path, field, value):
    _studies(tmp_path)
    path = tmp_path / "adaptive-404/summary.json"
    study = json.loads(path.read_text())
    row = study
    *keys, key = field.split(".")
    for token in keys:
        row = row[int(token) if token.isdigit() else token]
    row[key] = value
    path.write_text(json.dumps(study))
    with pytest.raises(ValueError):
        summary.summarize(tmp_path, [404])


def test_reject_duplicate_seeds_and_duplicate_features_across_partitions(tmp_path):
    with pytest.raises(ValueError, match="distinct seeds"):
        summary.summarize(tmp_path, [404, 404])
    with pytest.raises(ValueError, match="across partitions"):
        summary.summarize(tmp_path, [301])


def test_validation_replay_mutes_only_new_outputs_without_editing_checkpoint(tmp_path):
    dataset, _, _ = summary._split(load_iris(), 404)
    model = iris.build_brain(seed=404)
    growth = iris.CortexGrowth(model, "scheduled", initial_weight=.01, stdp_scale=1.)
    growth.after_epoch(3, model, None, None, None)
    growth.begin_epoch()
    # Give the additional cells enough drive to make the ablation observable.
    path = model.get_projection("cortex", "motor")
    path.syn_weight[path.syn_alive & (path.syn_pre >= 20)] = 10
    protocol = {"config": {"CORTEX_MODE": "scheduled"}, "source_sha256": {}, "dataset": dataset}
    X, y = summary.encoded_partition(protocol, "validation")
    validation = iris.evaluation_payload(iris.evaluate(model, X, y))
    study = dict(protocol, best_epoch=4, epochs=[{}, {}, {}, {"validation": validation}])
    folder = tmp_path / "checkpoints/selected"
    save_training_checkpoint(model, folder, {"protocol": protocol, "completed_epochs": 4,
                                             "selected_by": "validation"})
    before = directory_digest(folder)
    result = summary._check_selected(tmp_path, study, 40)
    assert result["validation_reproduced"]
    assert result["muted_new_outputs"]["changed_counts"] > 0
    assert result["muted_new_outputs"]["changed_predictions"] > 0
    assert directory_digest(folder) == before
    with pytest.raises(ValueError, match="selected cortex"):
        summary._check_selected(tmp_path, study, 20)
