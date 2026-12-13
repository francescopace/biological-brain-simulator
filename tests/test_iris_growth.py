"""Functional, state-preserving growth on the Iris motor pathway."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from examples import iris_benchmark as iris
from examples.iris_growth import CortexGrowth
from examples.mnist_optimization_check import simulation_digest
from examples.training_checkpoint import load_training_checkpoint
from src.region import _SYN_SPECS


def build(mode):
    brain = iris.build_brain(seed=404)
    growth = CortexGrowth(brain, mode, initial_weight=iris.READOUT_INIT_WEIGHT,
                          stdp_scale=iris.STDP_SCALE)
    return brain, growth


def test_growth_activates_the_same_cells_and_edges_as_the_large_network():
    brain, growth = build("scheduled")
    large, full = build("large")
    population = brain.regions["cortex"]
    for epoch in range(1, 16):
        growth.begin_epoch()
        n = 20 * (1 + sum(epoch > t for t in (3, 7, 11)))
        assert population.n_neurons == population.n_alive_neurons == n
        assert not population.neuron_alive[n:].any()
        for field in ("a", "b", "c", "d", "neuron_type"):
            assert torch.equal(getattr(population, field)[:n], getattr(full.cortex, field)[:n])
        for (path, _), (reference, _) in zip(growth.paths, full.paths):
            count = path.n_synapses
            assert path.syn_alive[:count].all() and not path.syn_alive[count:].any()
            if path is population or path.source_name == "cortex":
                assert (path.syn_pre[:count] < n).all()
            if path is population or path.target_name == "cortex":
                assert (path.syn_post[:count] < n).all()
            for name, _, _ in _SYN_SPECS:
                assert torch.equal(getattr(path, name)[:count], getattr(reference, name)[:count])
        growth.after_epoch(epoch, brain, None, None, None)
    assert simulation_digest(brain) == simulation_digest(large)


def test_new_cells_are_pristine_and_existing_circuit_keeps_its_state():
    brain, growth = build("scheduled")
    cortex = brain.regions["cortex"]
    readout = brain.get_projection("cortex", "motor")
    X = iris.place_field_encode(np.full((1, 4), .5))
    iris.train_one_sample(brain, X[0], 1, .1, .05)
    old_count = readout.n_synapses
    before = readout.syn_weight[:old_count].clone()
    assert (before != iris.READOUT_INIT_WEIGHT).any()
    assert not cortex.neuron_age[20:].any()
    voltage = cortex.v[:20].clone()
    clock = brain.step_count
    growth.after_epoch(3, brain, None, None, None)
    assert cortex.n_neurons == 20
    growth.begin_epoch()
    assert cortex.n_neurons == 40
    assert brain.step_count == clock
    assert torch.equal(cortex.v[:20], voltage)
    assert not cortex.spike_buffer[:, 20:].any()
    assert not cortex.total_spikes[20:].any()
    assert torch.equal(readout.syn_weight[:old_count], before)
    new = slice(old_count, readout.n_synapses)
    assert (readout.syn_weight[new] == iris.READOUT_INIT_WEIGHT).all()
    assert (readout.syn_resource[new] == 1).all()
    assert not readout.syn_eligibility[new].any()
    iris.train_one_sample(brain, X[0], 1, .1, .05)
    assert cortex.total_spikes[20:40].sum() > 0
    assert (readout.syn_weight[new] != iris.READOUT_INIT_WEIGHT).any()


@pytest.mark.parametrize("positive", [True, False])
def test_both_readouts_share_one_selective_dopamine_pulse(positive):
    brain, _ = build("small")
    brain.disable_oscillations()
    brain.disable_memory()
    paths = iris._readouts(brain)
    assert {p.source_name for p in paths} == {"input", "cortex"}
    for path in paths:
        path.syn_weight[:path.n_synapses] = .5
        path.syn_eligibility[:path.n_synapses] = .2
    iris._reinforce_motor(brain, 1, .1, positive)
    assert brain.step_count == 10
    for path in paths:
        selected = path.syn_post[:path.n_synapses] == 1
        change = path.syn_weight[:path.n_synapses] - .5
        assert torch.all(change[selected] > 0 if positive else change[selected] < 0)
        assert not change[~selected].any()
        assert brain.dopamine(brain.projection_target(path.source_name, "motor")) == 0


@pytest.mark.parametrize("responses, errors, expected", [
    (0, 0, [4, 8, 12]), (11, 5, [4, 8, 12]), (24, 1, [4, 8, 12]),
    (12, 2, [2, 6, 10]), (24, 4, [2, 6, 10]),
])
def test_controller_uses_non_silent_errors_within_windows(responses, errors, expected):
    brain, growth = build("adaptive")
    X = np.arange(96)[:, None]
    y = np.arange(96) % 3

    def evaluate(model, inputs, labels):
        assert model is brain
        np.testing.assert_array_equal(np.bincount(labels), [8, 8, 8])
        np.testing.assert_array_equal(y[inputs[:, 0]], labels)
        pred = labels.copy()
        pred[responses:] = -1
        pred[:errors] = (labels[:errors] + 1) % 3
        return SimpleNamespace(spike_predictions=pred)

    births = []
    for epoch in range(1, 16):
        growth.begin_epoch()
        row = growth.after_epoch(epoch, brain, X, y, evaluate)
        if row["reason"]:
            births.append(epoch)
            assert row["probe"]["errors"] == errors
            assert row["probe"]["responded"] == responses
    assert births == expected
    assert growth.cortex.n_neurons == 80


def test_adaptive_probe_is_side_effect_free():
    brain, growth = build("adaptive")
    before = simulation_digest(brain)
    y = np.repeat(np.arange(3), 8)
    row = growth.after_epoch(2, brain, np.ones((24, 80)), y, iris.evaluate)
    assert row["probe"] is not None
    assert simulation_digest(brain) == before


def test_selected_checkpoint_precedes_birth_and_test_is_scored_once(monkeypatch, tmp_path):
    monkeypatch.setattr(iris, "EPOCHS", 4)
    monkeypatch.setattr(iris, "train_one_sample", lambda *args, **kwargs: -1)
    visits = []

    def evaluate(brain, X, y):
        visits.append((len(y), brain.regions["cortex"].n_neurons))
        # Peak at the last epoch before growth, with a tie immediately afterwards.
        score = float(len(visits) >= 4)
        pred = y.copy() if score else np.full(len(y), -1)
        return iris.IrisEvaluation(score, score, pred, pred.copy(), np.eye(3, dtype=int)[y] * int(score))

    monkeypatch.setattr(iris, "evaluate", evaluate)
    output = tmp_path / "run"
    result = iris.main(output=output, seed=404, cortex="scheduled")
    assert result["best_epoch"] == 3
    assert visits == [(24, 20)] * 4 + [(24, 40), (30, 20)]
    protocol = {key: result[key] for key in ("config", "source_sha256", "dataset")}
    for label, size in (("epoch_003", 20), ("epoch_004", 40), ("selected", 20)):
        saved, _ = load_training_checkpoint(output / "checkpoints" / label, protocol)
        assert saved.regions["cortex"].n_neurons == size
        assert saved.get_projection("cortex", "motor").plasticity_enabled
