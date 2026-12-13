"""Paired recruitment and data boundaries for the compact Iris experiment."""

import copy
import json

import numpy as np
import pytest

from examples import iris_specialization as study
from examples.iris_specialization import iris
from examples.mnist_optimization_check import simulation_digest


def build():
    brain = iris.build_brain(seed=502)
    growth = study.CortexGrowth(brain, "small", initial_weight=.01, stdp_scale=1.)
    growth.next_size = 40
    growth.begin_epoch()
    return brain


def test_shared_epoch_keeps_the_iris_reward_schedule(monkeypatch):
    seen = []

    def train(brain, x, label, reward_amount, punish_amount):
        seen.append((label, reward_amount, punish_amount))
        return -1 if label == 1 else label

    monkeypatch.setattr(iris, "train_one_sample", train)
    for epoch in (10, 11):
        assert iris.train_epoch(None, [0, 1], [0, 1], [1, 0], epoch) == (.5, .5)
    assert seen == [(1, .1, .05), (0, .1, .05), (1, .05, .05), (0, .05, .05)]


def test_folds_have_disjoint_features_and_test_each_row_once():
    raw = iris.load_iris()
    held_out = []
    for fold in range(study.FOLDS):
        train, val, test = study.split(fold)
        assert [len(train), len(val), len(test)] == [96, 24, 30]
        assert sorted(np.concatenate((train, val, test))) == list(range(150))
        for ids in (train, val, test):
            assert (101 in ids) == (142 in ids)
            assert np.all(np.bincount(raw.target[ids]) == len(ids) // 3)
        held_out.extend(test)
    assert sorted(held_out) == list(range(150))
    with pytest.raises(ValueError):
        study.split(5)


def test_probe_uses_independent_spike_counts_and_preserves_training_state():
    model = build()
    X = iris.place_field_encode(np.array([[.2, .4, .6, .3], [.6, .4, .1, .1]]))
    iris.train_one_sample(model, X[0], 1, .1, .05)
    before = simulation_digest(model)
    inputs, counts = study.probe(model, X)
    assert inputs.shape == (2, 80) and inputs.max() > 0
    expected = iris.evaluate(model, X, np.array([1, 0]))
    np.testing.assert_array_equal(counts * iris.TEST_REPEATS, expected.counts)
    reverse = study.probe(model, X[::-1].copy())
    for array, backward in zip((inputs, counts), reverse):
        np.testing.assert_array_equal(array, backward[::-1])
    assert before == simulation_digest(model)


def test_pairs_prioritize_errors_then_low_margins_and_match_class_and_access():
    brain = build()
    rng = np.random.default_rng(42)
    inputs = rng.integers(0, 5, size=(96, 80))
    labels = np.repeat(np.arange(3), 32)
    outputs = np.eye(3, dtype=int)[labels] * 4
    outputs[32] = [0, 1, 5]
    outputs[33] = [0, 2, 2]
    outputs[34] = [0, 0, 0]
    pairs = study.assignments(brain, inputs, outputs, labels, 1)
    assert pairs == study.assignments(brain, inputs, outputs, labels, 1)
    assert [p["focused"][0] for p in pairs if p["margin"] <= 0] == [32, 33]
    assert not any(pair["silent"] for pair in pairs)
    path = brain.get_projection("cortex", "motor")
    assert {p["cell"] for p in pairs} == set(path.syn_pre[path.syn_alive].tolist()) - set(range(20))
    for kind in ("focused", "uniform"):
        assert len({p[kind][0] for p in pairs}) == len(pairs)
    for pair in pairs:
        anchor, rival = pair["focused"]
        ctrl, other = pair["uniform"]
        assert labels[anchor] == labels[ctrl] != labels[rival] == labels[other]
        eligible = path.syn_alive & (path.syn_pre == pair["cell"])
        assert labels[anchor] in path.syn_post[eligible].tolist()
        if anchor == 32:
            assert labels[rival] == 2
            d = ((inputs - inputs[anchor]) ** 2).sum(axis=1)
            assert d[rival] == d[labels == 2].min()


@pytest.mark.parametrize("arm", ["focused", "uniform"])
def test_permutation_changes_only_new_sensory_weights_and_preserves_histograms(arm):
    model = build()
    before = copy.deepcopy(model)
    rng = np.random.default_rng(1)
    inputs = rng.integers(0, 6, size=(96, 80))
    pairs = study.assignments(model, inputs, np.zeros((96, 3), dtype=int),
                              np.repeat(np.arange(3), 32), 4)
    assert all(p["silent"] for p in pairs)
    study.specialize(model, inputs, pairs, arm)
    path = model.get_projection("input", "cortex")
    original = before.get_projection("input", "cortex")
    for pair in pairs:
        anchor, rival = pair[arm]
        mask = path.syn_alive & (path.syn_post == pair["cell"])
        pre = path.syn_pre[mask].cpu().numpy()
        delta = inputs[anchor, pre] - inputs[rival, pre]
        w0 = original.syn_weight[mask].cpu().numpy()
        w1 = path.syn_weight[mask].cpu().numpy()
        np.testing.assert_array_equal(np.sort(w1), np.sort(w0))
        assert delta @ w1 > delta @ w0
        path.syn_weight[mask] = original.syn_weight[mask]
    assert simulation_digest(model) == simulation_digest(before)
    with pytest.raises(ValueError):
        study.specialize(model, inputs, [dict(pairs[0], cell=0)], arm)


def test_shared_prefix_and_post_birth_validation_lock_all_choices_before_test(tmp_path, monkeypatch):
    events = []
    orders = {}

    def train(model, X, y, order, epoch):
        assert len(y) == 96
        orders.setdefault(epoch, []).append(order.tolist())
        events.append(("train", epoch))

    def probe(model, X):
        assert len(X) == 96 and model.regions["cortex"].n_neurons == 20
        events.append(("probe", len(X)))
        return (X * 5).astype(int), np.zeros((96, 3), dtype=int)

    def evaluate(model, X, y):
        events.append(("eval", len(y)))
        counts = np.eye(3, dtype=int)[y]
        return iris.IrisEvaluation(1., 1., y, y, counts)

    monkeypatch.setattr(iris, "train_epoch", train)
    monkeypatch.setattr(iris, "evaluate", evaluate)
    monkeypatch.setattr(study, "probe", probe)
    folder = tmp_path / "fold"
    study.run_fold(0, folder)
    assert events[:8] == [("train", i) for i in range(1, 8)] + [("probe", 96)]
    assert events[-4:] == [("eval", 30)] * 4
    assert events.count(("eval", 30)) == 4
    assert events.count(("eval", 24)) == 32
    for epoch, permutations in orders.items():
        assert len(permutations) == (1 if epoch <= 7 else 4)
        assert all(p == permutations[0] for p in permutations)
    data = json.loads((folder / "summary.json").read_text())
    for arm, result in data["arms"].items():
        assert result["best_epoch"] == 8
        model, _ = study.load_training_checkpoint(folder / arm, data["protocol"])
        assert model.regions["cortex"].n_neurons == (20 if arm == "fixed" else 40)
    with pytest.raises(FileExistsError):
        study.run_fold(0, folder)
