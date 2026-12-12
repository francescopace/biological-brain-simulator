"""Split boundaries and protocol compatibility for MNIST diagnosis sweeps."""

from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from examples import mnist_benchmark as mn
from examples import mnist_diagnosis as diagnosis
from src.neuron import FiringPattern, NeuronType
from src.region import Region, RegionType


def test_sweep_uses_disjoint_train_rows_and_never_reads_test_labels(monkeypatch):
    images = np.random.default_rng(42).integers(1, 256, size=(60_020, 4))
    labels = (np.arange(len(images)) % 10).astype(str)
    labels[60_000:] = "blocked"
    images[60_000:] = 0
    raw = SimpleNamespace(data=images, target=labels)
    monkeypatch.setattr(mn, "fetch_openml", lambda *args, **kwargs: raw)
    monkeypatch.setattr(mn, "load_reduced_mnist", Mock(side_effect=AssertionError))
    config = replace(diagnosis.FAST_BASE, train_per_class=4, readout_per_class=2, test_per_class=3)
    train, y, valid, labels = diagnosis.load_dataset(config)
    np.testing.assert_array_equal(np.bincount(y), [4] * 10)
    np.testing.assert_array_equal(np.bincount(labels), [3] * 10)
    assert np.all(train > 0) and np.all(valid > 0)
    assert not set(map(tuple, train)) & set(map(tuple, valid))
    # Sweep parameters cannot affect the split. New replays use those same rows.
    replay = diagnosis.ProtocolConfig.from_reference(asdict(replace(config, stdp_scale=0.1)))
    for left, right in zip((train, y, valid, labels), diagnosis.load_reference_dataset(replay)):
        np.testing.assert_array_equal(left, right)


def test_historical_replay_is_explicit_and_unavailable_to_sweeps(monkeypatch):
    saved = {"seed": 19, "train_per_class": 100, "test_per_class": 20}
    old = diagnosis.ProtocolConfig.from_reference(saved)
    assert old.learning_rule == "pair"
    assert old.evaluation_split == "canonical_test"
    assert "evaluation_split" not in saved
    loader = Mock()
    monkeypatch.setattr(mn, "load_reduced_mnist", loader)
    with pytest.raises(ValueError, match="training-only"):
        diagnosis.train_protocol(old, "legacy")
    with pytest.raises(ValueError, match="training-only"):
        diagnosis.evaluate_protocol(None, old, None, None, None, None, "legacy")
    loader.assert_not_called()
    with diagnosis.patched_benchmark_globals(old):
        assert mn.EXC_TO_INH_WEIGHT == 8.0
        assert not mn.CENTER_TEMPLATE_VOLTAGE
        diagnosis.load_reference_dataset(old)
    loader.assert_called_once_with(classes=mn.CLASSES, **saved)
    assert mn.EXC_TO_INH_WEIGHT == 64.0
    assert mn.CENTER_TEMPLATE_VOLTAGE


def test_training_forwards_learning_rule_and_preserves_explicit_choices(monkeypatch):
    monkeypatch.setattr(diagnosis, "load_dataset", lambda _: (np.ones((2, 4)), None, [], []))
    monkeypatch.setattr(diagnosis, "save_trained_brain", Mock())
    monkeypatch.setattr(mn, "build_brain", Mock())
    train = Mock()
    monkeypatch.setattr(mn, "train_unsupervised", train)
    assert diagnosis.FAST_BASE.learning_rule == "pair_arrival"
    for rule in ("pair_arrival", "pair"):
        config = replace(diagnosis.FAST_BASE, learning_rule=rule)
        diagnosis.train_protocol(config, "sample")
        assert train.call_args.kwargs["learning_rule"] == rule


def test_competition_sweep_changes_competing_neurons_voltage(monkeypatch):
    voltages = []

    def pulse(config, label):
        cortex = Region("cortex", RegionType.ASSOCIATION, max_neurons=4)
        for _ in range(2):
            cortex.add_neuron(NeuronType.EXCITATORY, FiringPattern.REGULAR_SPIKING)
        for _ in range(2):
            cortex.add_neuron(NeuronType.INHIBITORY, FiringPattern.FAST_SPIKING)
        with diagnosis.patched_benchmark_globals(config):
            mn.wire_cortex_microcircuit(cortex)
        cortex.v[0] = 35.0
        for step in (1, 2, 3):
            cortex.step(float(step), step)
        assert cortex.total_spikes[:4].tolist() == [1, 0, 1, 0]
        voltages.append(float(cortex.v[1]))
        return (None,) * 5

    monkeypatch.setattr(diagnosis, "train_protocol", pulse)
    monkeypatch.setattr(diagnosis, "evaluate_protocol", lambda *args: {
        "accuracy": 0.0, "label_entropy": 0.0, "max_class_share": 0.0,
    })
    diagnosis.run_competition_sweep()
    assert voltages[0] > voltages[1] > voltages[2]
