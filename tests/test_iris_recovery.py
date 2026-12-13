"""Checks for the calibrated motor-spike readout on cortex-only Iris networks."""

import json

import numpy as np
import pytest
import torch

from examples import iris_benchmark as iris, iris_paths as paths, iris_recovery as recovery


def test_fit_uses_only_first_spike_and_normalizes_per_target():
    y = np.repeat(np.arange(3), 2)
    spikes = np.zeros((6, 80, 4), dtype=bool)
    for cls in range(3):
        spikes[y == cls, 11 + cls, cls] = True
    pre = np.array([0, 3, 1, 3, 2, 3])
    post = np.repeat(np.arange(3), 2)
    result = recovery.fit(spikes, y, pre, post)
    assert result["delays"][::2] == [12, 11, 10]
    # The silent afferent ties at all delays and keeps the lower bound.
    assert result["delays"][1::2] == [3] * 3
    np.testing.assert_allclose(np.bincount(post, result["weights"]), np.ones(3))
    np.testing.assert_allclose(result["weights"][1::2], [recovery.FLOOR / (1 + recovery.FLOOR)] * 3)
    spikes[:, 17, :] = spikes.any(axis=1)
    assert recovery.fit(spikes, y, pre, post) == result
    with pytest.raises(ValueError, match="each class"):
        recovery.fit(spikes[:4], y[:4], pre, post)


def test_gain_and_delay_controls_leave_wiring_and_source_intact():
    model = paths.build(502, "cortical")
    original = model.get_projection("cortex", "motor")
    n = original.n_synapses
    weights = original.syn_weight[:n].clone()
    delays = original.syn_delay[:n].clone()
    result = dict(weights=[1 / n] * n, delays=[11] * n)
    result["weights"][0] = 1.
    for mode in recovery.MODES:
        variant = recovery.intervene(model, mode, result, 40)
        path = variant.get_projection("cortex", "motor")
        for field in ("syn_pre", "syn_post", "syn_alive"):
            assert torch.equal(getattr(path, field), getattr(original, field))
        direct = variant.get_projection("input", "motor")
        assert not direct.syn_weight[:direct.n_synapses].any()
        if mode in ("trained", "gain"):
            assert torch.equal(path.syn_weight[:n], weights * (4 if mode == "gain" else 1))
        else:
            assert path.syn_weight[0] == path.syn_max_weight[0]
            assert torch.allclose(path.syn_weight[1:n], torch.full_like(weights[1:n], 40 / n))
        if mode in ("trained", "gain", "original"):
            assert torch.equal(path.syn_delay[:n], delays)
        else:
            assert path.syn_delay[:n].eq(9 if mode == "common" else 11).all()
    assert torch.equal(weights, original.syn_weight[:n])
    assert torch.equal(delays, original.syn_delay[:n])


@pytest.mark.skipif(iris.DEVICE.type != "cpu", reason="Uses independent CPU copies")
def test_independent_trace_matches_scalar_spikes_and_preserves_input():
    model = paths.build(502, "cortical")
    _, X, y, *_ = paths.protocol_and_data(0)
    trace = recovery.record(model, X[:3])
    diagnostics = recovery.diagnose(trace)
    assert min(diagnostics["first_ms"]) > 0
    assert diagnostics["cortical_spikes"] == trace[0].sum((1, 2)).tolist()
    cm = model.get_projection("cortex", "motor")
    cm.syn_weight[:cm.n_synapses] = 8.
    active = recovery.record(model, X[:3])
    assert active[3].any()
    assert np.array_equal(active[0], trace[0])
    expected = iris.evaluate(model, X[:3], y[:3])
    np.testing.assert_array_equal(active[3].sum(1) * iris.TEST_REPEATS, expected.counts)
    for a, b in zip(active, recovery.record(model, X[:3][::-1]), strict=True):
        np.testing.assert_array_equal(a, b[::-1])
    assert model.step_count == 0
    with pytest.raises(ValueError, match="silent baseline"):
        recovery.diagnose(active)
    with pytest.raises(ValueError, match="direct sensory"):
        recovery.record(paths.build(502, "both"), X[:1])


def test_silence_ties_and_validation_selection():
    pred, ties = recovery.decisions([[0, 0, 0], [1, 1, 0], [0, 2, 3]])
    assert pred.tolist() == [-1, 0, 2] and ties == 1
    with pytest.raises(ValueError, match="counts"):
        recovery.decisions([[0, -1, 4]])
    candidates = [dict(total=t, correct=c, silent=s)
                  for t, c, s in zip(recovery.TOTALS, (8, 10, 10, 10), (0, 2, 1, 1), strict=True)]
    assert recovery.choose(candidates) == 45
    with pytest.raises(ValueError, match="grid"):
        recovery.choose(candidates[1:])


def test_test_requires_exact_plan_replay(monkeypatch, tmp_path):
    output = tmp_path / "study"
    with pytest.raises(ValueError, match="plan"):
        recovery.run("test", None, output)
    choices = [{"total": 40}] * 10
    monkeypatch.setattr(recovery, "prepare", lambda root: dict(choices=choices))
    monkeypatch.setattr(recovery, "score", lambda *args: pytest.fail("Test after selection changed"))
    recovery.run("plan", None, output)
    assert json.loads((output / "plan.json").read_text())["choices"] == choices
    choices[2] = {"total": 35}
    with pytest.raises(ValueError, match="Calibration changed"):
        recovery.run("test", None, output)
    with pytest.raises(FileExistsError):
        recovery.run("plan", None, output)


def test_summary_counts_each_flower_once_and_compares_paired_predictions():
    labels = iris.load_iris().target
    folds, choices = [], []
    for arm in recovery.ARMS:
        for fold in range(paths.spec.FOLDS):
            ids = paths.spec.split(fold)[2]
            correct = np.eye(3, dtype=int)[labels[ids]]
            values = {mode: np.zeros_like(correct) for mode in recovery.MODES}
            values["aligned"] = correct
            values["gain"] = correct.copy()
            values["gain"][0] = 0
            folds.append(dict(fold=fold, arm=arm, ids=ids.tolist(), counts=values))
            choices.append(dict(source=dict(arm=arm), training=dict(first_ms=[-1, 13, 14])))
    plan = dict(choices=choices)
    report = recovery.summarize(plan, folds)
    for result in report.values():
        assert result["metrics"]["trained"]["silent_samples"] == len(labels)
        assert result["metrics"]["aligned"]["test_correct"] == len(labels)
        assert result["aligned_minus"]["gain"]["corrected"] == paths.spec.FOLDS
        assert result["training"]["late"] == paths.spec.FOLDS
        assert result["training"]["no_current"] == paths.spec.FOLDS
    folds[0] = folds[1]
    with pytest.raises(ValueError, match="coverage"):
        recovery.summarize(plan, folds)
