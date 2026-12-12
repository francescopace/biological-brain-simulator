"""End-to-end guards for the corrected benchmark and its matched controls."""

import copy
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from examples import mnist_benchmark as mn
from examples import mnist_learning_check as study
from examples.mnist_optimization_check import simulation_digest


def responses(spikes, voltages):
    spikes = np.asarray(spikes, dtype=np.int32)
    return mn.ReadoutResponses(np.arange(spikes.shape[1]), spikes, np.asarray(voltages, dtype=np.float32))


def test_centered_cosines_are_invariant_to_per_row_offsets_and_change_decisions():
    # Spike counts weakly favour the wrong class for the query. The negative
    # baseline makes raw voltage cosines almost identical.
    train = responses([[2, 1], [1, 2]], [[-64, -66], [-66, -64]])
    query = responses([[2, 1]], [[-66, -64]])
    labels = np.array([4, 7])
    classes = (4, 7)
    assert mn.template_predictions(train, labels, query, classes, center=False).tolist() == [4]
    original = copy.deepcopy(train)
    assert mn.template_predictions(train, labels, query, classes).tolist() == [7]
    np.testing.assert_array_equal(train.voltages, original.voltages)
    train.voltages[:] += np.array([[10], [-12]])
    query.voltages[:] += 17
    assert mn.template_predictions(train, labels, query, classes).tolist() == [7]


def test_centered_silent_template_abstains_and_negative_cosines_can_compete():
    v = np.array([-66., -64.])
    zero = np.zeros(2)
    templates = np.array([[1., -1.], [.5, -.5]])
    assert mn.classify_response(zero, v, np.zeros_like(templates), templates, (3, 5))[0] == 5
    assert mn.classify_response(zero, np.full(2, -65.), np.zeros_like(templates),
                                templates, (3, 5))[0] == -1


def test_ridge_selection_is_train_only_and_uses_actual_labels():
    labels = np.repeat([3, 7], 3)
    v = np.where(labels[:, None] == 3, [-61., -69.], [-69., -61.])
    train = responses(np.zeros_like(v), v)
    state, selected = mn.fit_ridge_readout(train, labels)
    assert selected in mn.tuning.candidate_grid()
    before = copy.deepcopy(state)
    query = responses(train.spikes, train.voltages + np.arange(6)[:, None])
    np.testing.assert_array_equal(mn.predict_ridge_readout(state, query), labels)
    mn.predict_ridge_readout(state, responses(train.spikes, v * 1e4))
    for key in state:
        np.testing.assert_array_equal(state[key], before[key])
    with pytest.raises(ValueError, match="align"):
        mn.fit_ridge_readout(train, labels[:-1])


@pytest.fixture
def tiny(monkeypatch):
    for name, value in {"N_INPUT": 4, "N_CORTEX_EXC": 8, "N_CORTEX_INH": 8,
                        "ASSIGN_PRESENT_STEPS": 12, "TEST_PRESENT_STEPS": 12,
                        "INPUT_TO_CORTEX_DENSITY": 1.}.items():
        monkeypatch.setattr(mn, name, value)
    rng = np.random.default_rng(42)
    return SimpleNamespace(data=rng.integers(0, 256, (60020, 4)), target=np.arange(60020) % 10)


@pytest.mark.parametrize("decoder", ["ridge_cv", "template", "legacy_template"])
def test_main_keeps_test_images_out_of_fitting(tiny, decoder, monkeypatch, capsys):
    train = tiny.data[:20] / 255.
    test = np.full((10, 4), .123)
    labels = tiny.target[:20]
    def load(**kwargs):
        assert kwargs["skip_test_per_class"] == 50
        return train, labels, test, labels[:10]

    monkeypatch.setattr(mn, "load_reduced_mnist", load)
    monkeypatch.setattr(mn, "train_unsupervised", lambda *args, **kw: None)
    original = mn.collect_readout_responses
    calls = []

    def collect(brain, images, **kwargs):
        calls.append(len(images))
        if len(calls) == 1:
            assert not np.any(images == .123)
        else:
            np.testing.assert_array_equal(images, test)
        return original(brain, images, **kwargs)

    monkeypatch.setattr(mn, "collect_readout_responses", collect)
    monkeypatch.setattr("sys.argv", ["mnist_benchmark", "--decoder", decoder])
    mn.main()
    assert calls == [20, 10]
    assert "Test accuracy" in capsys.readouterr().out


def test_reserved_test_excludes_historical_rows_without_changing_training(monkeypatch):
    rows = np.arange(62000)
    raw = SimpleNamespace(data=rows[:, None], target=rows % 10)
    monkeypatch.setattr(mn, "fetch_openml", lambda *a, **k: raw)
    monkeypatch.setattr(mn, "downsample_images", lambda x, **kw: x)
    train, labels, historical, _ = mn.load_reduced_mnist(train_per_class=20)
    other, other_labels, reserved, y = mn.load_reduced_mnist(
        train_per_class=20, skip_test_per_class=mn.HISTORICAL_TEST_PER_CLASS)
    np.testing.assert_array_equal(train, other)
    np.testing.assert_array_equal(labels, other_labels)
    np.testing.assert_array_equal(np.bincount(y), np.full(10, 50))
    assert not np.intersect1d(historical, reserved).size
    with pytest.raises(ValueError, match="canonical test samples"):
        mn.load_reduced_mnist(train_per_class=20, skip_test_per_class=151)


def test_matched_timing_has_an_exact_emission_control(tiny, tmp_path):
    config = study.LearningConfig(train_per_class=1, readout_per_class=1, validation_per_class=1,
                                  train_steps=35, rest_steps=4)
    assert config.learning_rule == "pair_arrival"
    assert study.LearningConfig.from_study({}).learning_rule == "pair"
    assert study.LearningConfig.from_study({}).exc_to_inh_weight == 8.
    data = study.prepare_dataset(tiny.data, tiny.target, config)
    initial = mn.build_brain(seed=42)
    initial.regions["cortex"].v[0] = 35.
    arm, _ = study.train_condition(copy.deepcopy(initial), data, config, 42,
                                  study.EMISSION_CONTROL, tmp_path/"control", {})
    old, _ = study.train_condition(copy.deepcopy(initial), data, replace(config, learning_rule="pair"),
                                  42, "stdp_normalized", tmp_path/"original", {})
    assert simulation_digest(arm) == simulation_digest(old)
    wrong = mn.ArrivalPairSTDP(initial)
    before = simulation_digest(arm)
    with pytest.raises(ValueError, match="Arrival history"):
        mn.present_sample(arm, data.train_X[0], 10, learn=True, learning_rule="pair_arrival",
                          arrival_rule=wrong)
    assert simulation_digest(arm) == before


def test_comparison_cli_pins_timing_and_readout_for_resume(tiny, tmp_path, monkeypatch):
    monkeypatch.setattr(mn, "fetch_openml", lambda *args, **kwargs: tiny)
    out = tmp_path / "study"
    options = ["study", "--seeds", "42", "--train-per-class", "2", "--readout-per-class", "2",
               "--validation-per-class", "1", "--train-steps", "12", "--inference-steps", "8",
               "--rest-steps", "2", "--output", str(out), "--compare-pair-timing", "--tune-readout"]
    monkeypatch.setattr("sys.argv", options)
    study.main()
    result = json.loads((out / "summary.json").read_text())
    assert result["complete"] and len(result["results"]) == 4
    assert len({row["initial_sha256"] for row in result["results"]}) == 1
    assert all("selected" in row["decoders"]["ridge_cv"] for row in result["results"])
    timing = result["timing_comparison"]
    assert timing["decoder"] == "ridge_spikes"
    assert len(timing["paired_effects"]) == 3
    assert len(result["pixel_template_baseline"]["predictions"]) == 10
    monkeypatch.setattr("sys.argv", options[:-1] + ["--resume"])
    with pytest.raises(ValueError, match="Cannot resume"):
        study.main()
