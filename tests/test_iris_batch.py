"""Parity between the optional batch helper and scalar independent inference."""

from unittest.mock import patch

import numpy as np
import pytest
import torch

from examples import iris_benchmark as iris
from examples.iris_batch import evaluate_batch
from examples.iris_growth import CortexGrowth
from examples.iris_specialization import split
from examples.mnist_optimization_check import simulation_digest
from src.synaptic_events import SynapseEventIndex


pytestmark = pytest.mark.skipif(iris.DEVICE.type != "cpu", reason="CPU batch evaluator")


def validation():
    raw = iris.load_iris()
    train, val, _ = split(0)
    X = iris.normalize_features(raw.data[val], raw.data[train].min(axis=0), raw.data[train].max(axis=0))
    return iris.place_field_encode(X), raw.target[val]


def check_parity(brain, X, y):
    before = simulation_digest(brain)
    expected = iris.evaluate(brain, X, y)
    with patch.object(iris, "evaluate", side_effect=AssertionError("unexpected scalar fallback")):
        actual = evaluate_batch(brain, X, y)
    assert iris.evaluation_payload(actual) == iris.evaluation_payload(expected)
    assert simulation_digest(brain) == before
    return actual


def test_silent_initial_network_uses_independent_voltage_fallback():
    X, y = validation()
    result = check_parity(iris.build_brain(seed=502), X[:5], y[:5])
    assert not result.counts.any()
    assert (result.spike_predictions == -1).all()
    assert (result.fallback_predictions >= 0).all()


@pytest.mark.parametrize("size, steps, rows", [(10, 80, 24), (14, 33, 6), (80, 48, 4)])
def test_active_readouts_and_prefixes_match_scalar_counts(size, steps, rows, monkeypatch):
    monkeypatch.setattr(iris, "TEST_PRESENT_STEPS", steps)
    X, y = validation()
    X, y = X[:rows], y[:rows]
    X[0] = 0  # Silence alongside spiking samples must survive the shared clock.
    brain = iris.build_brain(seed=502)
    CortexGrowth(brain, "small", initial_size=size, initial_weight=.01, stdp_scale=1.)
    rng = torch.Generator().manual_seed(502)
    for path in iris._readouts(brain):
        path.syn_weight[:path.n_synapses] = 2 * torch.rand(path.n_synapses, generator=rng)
    assert rows * brain.get_projection("input", "cortex").n_synapses >= SynapseEventIndex.min_synapses
    # Leave pending delayed spikes, depleted synapses and nonzero counters.
    iris.present(brain, X[-1], 29)
    result = check_parity(brain, X, y)
    assert result.spike_predictions[0] == -1
    assert result.counts[1:].any()
    assert (result.counts % iris.TEST_REPEATS == 0).all()


def test_extreme_thresholds_do_not_couple_adaptive_heun_steps():
    brain = iris.build_brain()
    X, y = validation()
    brain.regions["motor"].theta[0] = 500
    with patch.object(iris, "evaluate") as scalar:
        assert evaluate_batch(brain, X, y) is scalar.return_value
        scalar.assert_called_once_with(brain, X, y)


def test_invalid_samples():
    brain = iris.build_brain()
    with pytest.raises(ValueError, match="nonempty"):
        evaluate_batch(brain, [], [])
    with pytest.raises(ValueError, match="matching"):
        evaluate_batch(brain, [np.zeros(iris.N_INPUT)], [0, 1])
