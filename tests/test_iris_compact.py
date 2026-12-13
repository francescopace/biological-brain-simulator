"""Eligibility for small populations and separation of fitting from testing."""

import copy

import numpy as np
import pytest
import torch

from examples import iris_benchmark as iris
from examples import iris_compact as compact
from examples import iris_compact_score as score
from examples.iris_specialization import FOLDS


def test_growth_requires_repeated_confusion_and_ignores_silence():
    counts = np.array([[0, 0, 0], [3, 0, 0], [1, 0, 1], [1, 3, 0], [2, 2, 0]])
    y = np.array([0, 0, 2, 0, 1])
    assert compact.growth_size(counts[:4], y[:4])[0] == 10
    size, evidence = compact.growth_size(counts, y)
    assert size == 14 and evidence == [[0, 2, 1], [0, 0, 0], [0, 0, 0]]
    assert compact.growth_size(np.tile(counts, (4, 1)), np.tile(y, 4))[0] == 20


def test_feature_gains_are_scale_invariant_and_preserve_average():
    X = np.array([[1., 1., 1., 4.], [2., 2., 2., 4.], [3., 1., 2., 4.], [4., 2., 3., 4.]])
    y = np.array([0, 0, 1, 1])
    gains = score.feature_gains(X, y)
    np.testing.assert_allclose(gains, [3.2, 0, .8, 0])
    np.testing.assert_allclose(gains, score.feature_gains(X * [3., 2., .1, 4.] - 2, y))
    np.testing.assert_array_equal(score.feature_gains(np.zeros_like(X), y), np.ones(4))


def test_weighting_only_rescales_the_direct_projection_within_bounds():
    model = iris.build_brain(seed=502)
    original = copy.deepcopy(model)
    path = model.get_projection("input", "motor")
    path.syn_weight[:path.n_synapses] = 4.
    score.weight_readout(model, [0., .25, .75, 3.])
    for i, wanted in enumerate([0., 1., 3., 10.]):
        mask = path.syn_alive & (path.syn_pre // 20 == i)
        assert mask.sum() == 60 and torch.all(path.syn_weight[mask] == wanted)
    for a, b in zip(original.projections, model.projections):
        if b is not path:
            assert torch.equal(a.syn_weight, b.syn_weight)
        for field in ("syn_delay", "syn_pre", "syn_post", "syn_eligibility"):
            assert torch.equal(getattr(a, field), getattr(b, field))


def test_validation_ablation_is_local_and_reversible(monkeypatch):
    model = iris.build_brain(seed=502)
    path = model.get_projection("cortex", "motor")
    path.syn_weight[:path.n_synapses] = 1.
    saved = path.syn_weight.clone()
    direct = model.get_projection("input", "motor").syn_weight.clone()
    y = np.array([0, 1, 2])

    def muted(brain, X, labels):
        assert torch.equal(brain.get_projection("input", "motor").syn_weight, direct)
        active = path.syn_weight[:path.n_synapses]
        assert torch.equal(active, (path.syn_pre[:path.n_synapses] < 10).float())
        return iris.IrisEvaluation(1/3, 1/3, np.array([0, -1, 1]), y, None)

    monkeypatch.setattr(score, "evaluate_batch", muted)
    result = score._ablation(model, None, y, {"spike_predictions": y}, "cortex", 10)
    assert result == dict(correct=1, silent=1, changed=2)
    assert torch.equal(path.syn_weight, saved)


def test_train_select_then_score_keeps_test_out_of_model_selection(monkeypatch, tmp_path):
    seen = []

    def fake_train(model, X, y, order, epoch):
        assert len(y) == 96
        model.step_count += len(y) * 70

    def evaluate(model, X, y):
        seen.append(len(y))
        return iris.IrisEvaluation(1., 1., y.copy(), y.copy(), np.eye(3, dtype=int)[y])

    def probe(model, X):
        n = len(X)
        outputs = np.zeros((n, 3), dtype=int)
        outputs[:2, 1] = 1
        return (X * 5).astype(int), outputs

    monkeypatch.setattr(iris, "EPOCHS", 9)
    monkeypatch.setattr(iris, "train_epoch", fake_train)
    monkeypatch.setattr(iris, "evaluate", evaluate)
    monkeypatch.setattr(score, "evaluate_batch", evaluate)
    monkeypatch.setattr(compact.spec, "probe", probe)
    compact.run(0, 10, tmp_path)
    fit = score.feature_gains
    fitted = []

    def fit_spy(X, y):
        fitted.append((X, y))
        return fit(X, y)

    def weighted(model, X, y):
        # A tie for plain, a unique optimum in the second epoch for weighted.
        if model.step_count == 8 * 96 * 70:
            p = (y + 1) % 3
            return iris.IrisEvaluation(0., 0., p, p, np.eye(3, dtype=int)[p])
        return evaluate(model, X, y)

    with monkeypatch.context() as patch:
        patch.setattr(score, "feature_gains", fit_spy)
        patch.setattr(score, "evaluate_batch", weighted)
        plan = score.select(tmp_path, 0, 10)
    raw = iris.load_iris()
    train, _, _ = compact.spec.split(0)
    assert len(fitted) == 1
    np.testing.assert_array_equal(fitted[0][0], raw.data[train])
    np.testing.assert_array_equal(fitted[0][1], raw.target[train])
    assert set(seen) == {24}
    assert plan["arms"]["adaptive"]["size"] == 14
    for run in plan["arms"].values():
        assert run["selected"] == {"plain": 8, "weighted": 9}
    result = score.score(tmp_path, plan)
    assert seen.count(30) == 6
    checks = result["adaptive"]["weighted"]["muted_validation"]
    assert set(checks) == {"input", "cortex", "added"}
    assert checks["added"]["changed"] == 0
    with pytest.raises(FileExistsError):
        compact.run(0, 10, tmp_path)
    plan["arms"]["fixed10"]["epochs"][1]["weighted"]["counts"][0][0] += 1
    with pytest.raises(ValueError, match="reproduce"):
        score.score(tmp_path, plan)


def test_summary_counts_paired_rows_and_requires_all_folds():
    plans, results = [], []
    raw = iris.load_iris()
    for fold in range(FOLDS):
        dataset = compact.training_data(fold)[0]
        y = raw.target[dataset["test_ids"]]
        for start, names in compact.STARTS.items():
            arms, scores = {}, dict(fold=fold, start=start)
            for name in names:
                arms[name] = dict(size=start, cost={"steps": 17}, selected={"plain": 8, "weighted": 9})
                scores[name] = {}
                for key in score.READOUTS:
                    pred = y.copy()
                    if key == "plain":
                        pred[0] = -1
                    counts = (pred[:, None] == np.arange(3)).astype(int)
                    scores[name][key] = dict(spike_predictions=pred.tolist(), counts=counts.tolist(),
                                             silent_samples=int((pred < 0).sum()),
                                             spike_accuracy=float((pred == y).mean()))
            if start == 10:
                scores["logistic"] = y.tolist()
            plans.append(dict(protocol=dict(fold=fold, start=start, dataset=dataset), arms=arms))
            results.append(scores)
    summary = score.summarize(plans, results)
    assert summary["arms"]["fixed10_plain"]["silent_samples"] == FOLDS
    assert summary["arms"]["adaptive_weighted"]["test_correct"] == 150
    assert summary["adaptive_weighted_minus"]["fixed10_plain"]["corrected"] == FOLDS
    with pytest.raises(ValueError, match="Incomplete"):
        score.summarize(plans[:-1], results[:-1])
    with pytest.raises(ValueError, match="Repeated"):
        score.summarize(plans + plans[:1], results + results[:1])
    with pytest.raises(ValueError, match="different fold"):
        score.summarize(plans, results[2:] + results[:2])
    for bad in ([2], [3] * 30):
        with pytest.raises(ValueError, match="logistic"):
            score.summarize(plans, [dict(results[0], logistic=bad), *results[1:]])
    results[0]["adaptive"]["plain"]["spike_predictions"] = [0]
    with pytest.raises(ValueError, match="motor counts"):
        score.summarize(plans, results)
