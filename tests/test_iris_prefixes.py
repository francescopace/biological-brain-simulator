"""Variable cortical populations and newborn-only Iris specialization."""

import numpy as np
import pytest
import torch

from examples import iris_benchmark as iris
from examples.iris_growth import CortexGrowth
from examples.iris_specialization import assignments, specialize


def build(mode="small", **kwargs):
    brain = iris.build_brain(seed=502)
    growth = CortexGrowth(brain, mode, initial_weight=iris.READOUT_INIT_WEIGHT,
                          stdp_scale=iris.STDP_SCALE, **kwargs)
    return brain, growth


def test_variable_prefix_simulates_exactly_the_induced_subgraph():
    brain, growth = build(initial_size=10)
    _, full = build("large")
    cortex = growth.cortex
    assert cortex.n_neurons == 10
    previous = 0
    for size in (10, 14, 20):
        growth.next_size = size
        growth.begin_epoch()
        assert cortex.n_neurons == cortex.n_alive_neurons == size
        assert not cortex.neuron_age[previous:].any()
        for (path, _), (ref, _) in zip(growth.paths, full.paths):
            pre = ref.syn_pre[:ref.n_synapses]
            post = ref.syn_post[:ref.n_synapses]
            # Only cortical endpoints are bounded by the current prefix.
            if ref is full.cortex:
                live = (pre < size) & (post < size)
            else:
                live = (pre if ref.source_name == "cortex" else post) < size
            n = path.n_synapses
            assert n == int(live.sum())
            assert torch.equal(path.syn_pre[:n], pre[live])
            assert torch.equal(path.syn_post[:n], post[live])
            assert path.syn_alive[:n].all() and not path.syn_alive[n:].any()
        iris.present(brain, np.ones(iris.N_INPUT), n_steps=30)
        assert cortex.total_spikes[previous:size].sum() > 0
        assert not cortex.neuron_age[size:].any()
        assert not cortex.total_spikes[size:].any()
        assert not cortex.spike_buffer[:, size:].any()
        for path, _ in growth.paths:
            assert not path.syn_age[path.n_synapses:].any()
            assert not path.syn_total_tx[path.n_synapses:].any()
        previous = size


@pytest.mark.parametrize("mode, size", [("small", 20), ("adaptive", 20),
                                         ("scheduled", 20), ("large", 80)])
def test_default_sizes(mode, size):
    _, growth = build(mode)
    assert growth.cortex.n_neurons == size


@pytest.mark.parametrize("mode, size", [("small", -1), ("small", 0), ("small", 81),
                                         ("small", True), ("small", 10.5),
                                         ("adaptive", 10), ("scheduled", 10), ("large", 10)])
def test_invalid_initial_size(mode, size):
    with pytest.raises(ValueError):
        build(mode, initial_size=size)


def test_growth_rejects_shrinkage_and_overflow_before_mutating():
    _, growth = build(initial_size=10)
    counts = [p.n_synapses for p, _ in growth.paths]
    for size in (9, 81, 14.5, True):
        growth.next_size = size
        with pytest.raises(ValueError):
            growth.begin_epoch()
        assert growth.cortex.n_neurons == 10
        assert [p.n_synapses for p, _ in growth.paths] == counts


@pytest.mark.parametrize("arm", ["uniform", "focused"])
def test_specialization_only_reorders_newly_connected_cells(arm):
    brain, growth = build(initial_size=10)
    path = brain.get_projection("input", "cortex")
    original = path.syn_weight.clone()
    growth.next_size = 14
    growth.begin_epoch()
    y = np.repeat(np.arange(3), 32)
    x = np.random.default_rng(42).integers(0, 7, (len(y), iris.N_INPUT))
    pairs = assignments(brain, x, np.eye(3, dtype=int)[y], y, 42, start=10)
    motor = brain.get_projection("cortex", "motor")
    eligible = set(motor.syn_pre[motor.syn_alive].tolist()) & set(range(10, 14))
    assert eligible and {p["cell"] for p in pairs} == eligible
    for cell in (9, 14):
        with pytest.raises(ValueError, match="newly recruited"):
            specialize(brain, x, [dict(pairs[0], cell=cell)], arm, start=10)
    specialize(brain, x, pairs, arm, start=10)
    untouched = torch.ones_like(path.syn_alive)
    for cell in eligible:
        edges = path.syn_alive & (path.syn_post == cell)
        untouched[edges] = False
        old, new = original[edges], path.syn_weight[edges]
        assert not torch.equal(old, new)
        assert torch.equal(old.sort().values, new.sort().values)
    assert torch.equal(path.syn_weight[untouched], original[untouched])
