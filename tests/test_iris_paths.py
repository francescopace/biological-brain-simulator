"""Causal pathway controls, local input plasticity and paired Iris evaluation."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch

from examples import iris_benchmark as iris
from examples import iris_paths as paths
from examples import iris_paths_score as scoring


def test_inputs_are_matched_and_only_plastic_arm_changes_them():
    protocol, X, y, _, _, orders = paths.protocol_and_data(0)
    reference = paths.build(protocol["seed"], "both")
    for arm in paths.ARMS:
        model = paths.build(protocol["seed"], arm)
        expected = {"both": {"input", "cortex"}, "direct": {"input"},
                    "cortical": {"cortex"}, "plastic": {"cortex"}}[arm]
        assert {p.source_name for p in iris._readouts(model)} == expected
        initial = paths.weights(model)
        for p, q in zip(model.projections, reference.projections, strict=True):
            assert p.n_synapses == q.n_synapses
            for name in ("syn_pre", "syn_post", "syn_delay", "syn_alive"):
                assert torch.equal(getattr(p, name), getattr(q, name))
            if p.target_name == "motor" and p.source_name not in expected:
                assert not p.syn_weight[:p.n_synapses].any()
            else:
                assert torch.equal(p.syn_weight, q.syn_weight)
        iris.train_epoch(model, X, y, orders[0][:5], 1)
        change = paths.weight_check(model, initial, arm)
        assert (change["input-cortex"]["changed"] > 0) == (arm == "plastic")
        for src in ("input", "cortex"):
            assert (change[f"{src}-motor"]["changed"] > 0) == (src in expected)
    with pytest.raises(ValueError, match="Unknown"):
        paths.build(502, "uncertain")


def test_local_input_stdp_is_independent_of_motor_reward():
    model = paths.build(502, "plastic")
    _, X, _, _, _, _ = paths.protocol_and_data(0)
    initial = paths.weights(model)
    iris.present(model, X[0])
    assert model.reward_stdp.dopamine == {}
    assert not model.get_projection("input", "cortex").syn_eligibility.any()
    check = paths.weight_check(model, initial, "plastic")
    assert check["input-cortex"]["changed"] > 0
    assert check["cortex-motor"]["changed"] == 0
    model.get_projection("input", "motor").syn_weight[0] = 1
    with pytest.raises(ValueError, match="disabled"):
        paths.weight_check(model, initial, "plastic")


def test_cortical_spikes_are_independent_and_share_motor_presentations():
    model = paths.build(502, "plastic")
    _, _, _, V, v, _ = paths.protocol_and_data(0)
    initial = paths.weights(model)
    spikes, motor, contacts = scoring.record(model, V[:3])
    assert spikes.shape == (3, paths.BLOCK)
    assert spikes.sum() > 0
    assert contacts["input-motor"] == 0
    assert contacts["input-cortex"] > 0 and contacts["cortex-motor"] > 0
    np.testing.assert_array_equal(motor * iris.TEST_REPEATS, iris.evaluate(model, V[:3], v[:3]).counts)
    reversed_spikes, reversed_motor, other = scoring.record(model, V[:3][::-1].copy())
    assert contacts == other
    np.testing.assert_array_equal(spikes, reversed_spikes[::-1])
    np.testing.assert_array_equal(motor, reversed_motor[::-1])
    assert model.step_count == 0
    for key, w in paths.weights(model).items():
        assert torch.equal(w, initial[key])


def test_select_before_testing_uses_earliest_tie_and_checks_replay(monkeypatch, tmp_path):
    seen = []

    def train(model, X, y, order, epoch):
        assert len(y) == 96
        model.step_count += epoch

    def validate(model, X, y):
        seen.append(len(X))
        counts = np.eye(3, dtype=int)[y]
        return iris.IrisEvaluation(1., 1., y.copy(), y.copy(), counts)

    monkeypatch.setattr(iris, "EPOCHS", 9)
    monkeypatch.setattr(iris, "train_epoch", train)
    monkeypatch.setattr(paths, "evaluate_batch", validate)
    monkeypatch.setattr(iris, "evaluate", validate)
    paths.train(tmp_path, 0, "direct")
    plan = scoring.select(tmp_path, 0, "direct")
    assert plan["epoch"] == 8
    assert set(plan["checkpoints"]) == {"8", "9"}
    assert seen == [24, 24, 24, 24]
    with pytest.raises(FileExistsError):
        paths.train(tmp_path, 0, "direct")
    _, train_x, train_y, _, _, _ = paths.protocol_and_data(0)

    def record(model, X):
        if len(X) == 96:
            np.testing.assert_array_equal(X, train_x)
        seen.append(len(X))
        return np.zeros((len(X), paths.BLOCK), dtype=int), np.zeros((len(X), 3), dtype=int), {}

    fitted_counts = []

    class Probe:
        def __init__(self, **options):
            pass

        def fit(self, X, y):
            assert len(X) == 96
            fitted_counts.append(X.shape[1])
            np.testing.assert_array_equal(y, train_y)
            return self

        def predict(self, X):
            return np.zeros(len(X), dtype=int)

    monkeypatch.setattr(scoring, "record", record)
    monkeypatch.setattr(iris, "LogisticRegression", Probe)
    result = scoring.score(tmp_path, plan)
    assert result["motor"] == [-1] * 30
    assert 0 < len(result["projecting_cells"]) < paths.BLOCK
    assert fitted_counts == [paths.BLOCK, paths.BLOCK, len(result["projecting_cells"])]
    assert seen[-4:] == [96, 30, 96, 30]
    plan["checkpoints"]["8"] = "invalid"
    with pytest.raises(ValueError, match="Checkpoint changed"):
        scoring.score(tmp_path, plan)
    history = tmp_path / "fold-0/direct/training.json"
    log = json.loads(history.read_bytes())
    log["epochs"][-1]["validation"]["counts"][0] = [0, 0, 0]
    history.write_text(json.dumps(log))
    with pytest.raises(ValueError, match="motor counts"):
        scoring.select(tmp_path, 0, "direct")
    with pytest.raises(ValueError, match="record changed"):
        scoring.score(tmp_path, plan)


def test_lock_all_folds_before_test_and_pool_matching_ids(monkeypatch, tmp_path):
    locked = tmp_path / "evaluation/selection.json"

    def select(root, fold, arm):
        assert not locked.exists()
        return dict(fold=fold, arm=arm, epoch=8)

    def score(root, choice):
        assert len(json.loads(locked.read_bytes())["plans"]) == 20
        ids = paths.spec.split(choice["fold"])[2]
        y = iris.load_iris().target[ids]
        motor = y.copy()
        if choice["arm"] == "cortical":
            motor[0] = -1
        counts = (motor[:, None] == np.arange(3)).astype(int)
        return dict(**choice, ids=ids.tolist(), motor=motor.tolist(), motor_counts=counts.tolist(),
                    probe=y.tolist(), terminal_probe=y.tolist(), terminal_projecting_probe=y.tolist())

    monkeypatch.setattr(scoring, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(scoring, "select", select)
    monkeypatch.setattr(scoring, "score", score)
    scoring.run(tmp_path, 2)
    plans = json.loads(locked.read_bytes())["plans"]
    report = json.loads((locked.parent / "summary.json").read_bytes())
    assert report["selection_sha256"] == hashlib.sha256(locked.read_bytes()).hexdigest()
    assert report["arms"]["cortical"]["motor"]["silent_samples"] == 5
    assert report["arms"]["cortical"]["probe"]["test_correct"] == 150
    assert report["comparisons"]["plastic_minus_cortical"]["motor"]["corrected"] == 5
    with pytest.raises(FileExistsError):
        scoring.run(tmp_path, 2)
    results = report["scores"]
    with pytest.raises(ValueError, match="mismatched"):
        scoring.summarize(plans, results[::-1])
    with pytest.raises(ValueError, match="Incomplete"):
        scoring.summarize(plans[:-1], results[:-1])
    with pytest.raises(ValueError, match="Invalid prediction"):
        scoring.summarize(plans, [dict(results[0], probe=[1]), *results[1:]])
    with pytest.raises(ValueError, match="motor counts"):
        scoring.summarize(plans, [dict(results[0], motor=[-1] * 30), *results[1:]])
