"""Verify paired out-of-fold accounting from synthetic spike-count records."""

import json
import sys

import numpy as np
import pytest
from sklearn.datasets import load_iris

import examples.iris_specialization_summary as summary


def _evaluation(y, errors=(), silent=()):
    preds = y.copy()
    preds[list(errors)] = (preds[list(errors)] + 1) % 3
    counts = np.eye(3, dtype=int)[preds]
    counts[list(silent)] = 0
    preds[list(silent)] = -1
    return {"counts": counts.tolist(), "spike_predictions": preds.tolist(),
            "silent_samples": len(silent), "spike_accuracy": float((preds == y).mean())}


def _studies(root):
    raw = load_iris()
    for fold in range(5):
        train, val, test = summary.split(fold)
        protocol = {"fold": fold, "seed": 502 + fold, "train_ids": train.tolist(),
                    "validation_ids": val.tolist(), "test_ids": test.tolist(),
                    "normalization_lo": raw.data[train].min(axis=0).tolist(),
                    "normalization_hi": raw.data[train].max(axis=0).tolist(),
                    "source_sha256": {"iris.py": "abc"}, "numpy": "2", "torch": "2", "sklearn": "1"}
        va, te = raw.target[val], raw.target[test]
        epochs = [{"epoch": i, "validation": _evaluation(va, () if i in (9, 10) else (0,))}
                  for i in range(8, 16)]
        tests = {"fixed": _evaluation(te), "random": _evaluation(te, [2]),
                 "uniform": _evaluation(te, [0, 1]), "focused": _evaluation(te, silent=[2])}
        arms = {k: {"epochs": epochs, "best_epoch": 9, "test": v} for k, v in tests.items()}
        study = {"protocol": protocol, "complete": True, "arms": arms, "baseline_predictions": te.tolist()}
        directory = root / f"fold-{fold}"
        directory.mkdir()
        (directory / "summary.json").write_text(json.dumps(study))


def test_pooled_summary_and_exclusive_output(tmp_path, monkeypatch):
    _studies(tmp_path)
    path = tmp_path / "summary.json"
    monkeypatch.setattr(sys, "argv", ["summary", "--root", str(tmp_path), "--output", str(path)])
    summary.main()
    result = json.loads(path.read_text())
    assert result["distinct_test_flowers"] == 150
    assert result["arms"]["logistic"]["test_correct"] == 150
    focused = result["arms"]["focused"]
    assert focused["test_correct"] == 145 and focused["silent_samples"] == 5
    assert np.asarray(focused["confusion"]).sum(axis=1).tolist() == [50, 50, 50]
    assert np.asarray(focused["confusion"])[:, 3].sum() == 5
    assert [r["selected_epoch"] for r in focused["runs"]] == [9] * 5
    paired = result["focused_minus_uniform"]
    assert (paired["corrected"], paired["regressed"]) == (10, 5)
    assert paired["gain_pp"] == pytest.approx(100 / 30)
    assert result["focused_minus_random"]["corrected"] == 0
    with pytest.raises(SystemExit):
        summary.main()
    assert json.loads(path.read_text()) == result


@pytest.mark.parametrize("field, value", [
    ("complete", False), ("protocol.seed", 777), ("protocol.source_sha256", {"other": "abc"}),
    ("protocol.normalization_lo", [0] * 4), ("protocol.test_ids", [0] * 30), ("protocol.torch", "1"),
    ("arms.focused.best_epoch", 10), ("arms.focused.epochs.0.epoch", 7),
    ("arms.fixed.epochs.0.validation.spike_accuracy", 1.), ("arms.random.test.counts", [[0, 0, -1]] * 30),
    ("arms.uniform.test.spike_predictions", [0] * 30), ("baseline_predictions", [-1] * 30),
])
def test_invalid_fold_records(tmp_path, field, value):
    _studies(tmp_path)
    path = tmp_path / "fold-1/summary.json"
    study = json.loads(path.read_text())
    row = study
    *keys, key = field.split(".")
    for token in keys:
        row = row[int(token) if token.isdigit() else token]
    row[key] = value
    path.write_text(json.dumps(study))
    with pytest.raises(ValueError):
        summary.summarize(tmp_path)


def test_repeated_folds_are_not_distinct_predictions(tmp_path, monkeypatch):
    fold = summary.split(0)
    monkeypatch.setattr(summary, "split", lambda _: fold)
    _studies(tmp_path)
    with pytest.raises(ValueError, match="exactly once"):
        summary.summarize(tmp_path)


def test_replay_checks_assignments_and_selected_spikes(tmp_path, monkeypatch):
    from examples import iris_specialization as study

    monkeypatch.setattr(study.iris, "train_epoch", lambda *args: None)
    monkeypatch.setattr(study.iris, "EPOCHS", 8)
    monkeypatch.setattr(study.iris, "TEST_PRESENT_STEPS", 4)
    folder = tmp_path / "fold-0"
    study.run_fold(0, folder)
    data = json.loads((folder / "summary.json").read_text())
    raw = load_iris()
    for arm in study.ARMS:
        result = summary._replay(folder, data, arm, raw)
        assert result["validation_reproduced"]
        if arm != "fixed":
            assert len(result["validation_spike_margins"]) == len(data["probe"]["pairs"])
    data["probe"]["pairs"][0]["cell"] = 1
    with pytest.raises(ValueError, match="assignments"):
        summary._replay(folder, data, "focused", raw)
    data["arms"]["fixed"]["epochs"][0]["validation"]["counts"][0][0] += 1
    with pytest.raises(ValueError, match="counts"):
        summary._replay(folder, data, "fixed", raw)
