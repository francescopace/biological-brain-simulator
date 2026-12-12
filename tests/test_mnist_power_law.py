"""Independent checks for the NumPy implementation of Diehl & Cook equation 3."""

import copy
import math

import numpy as np
import pytest

from examples.mnist_paper_reference import PowerLawConfig, ReferenceConfig, ReferenceNetwork


@pytest.fixture(autouse=True)
def numpy_backend(monkeypatch):
    monkeypatch.delenv("BRAIN_NATIVE_LIF", raising=False)


@pytest.mark.parametrize("kwargs", [
    {"power_eta": -.01}, {"power_eta": math.inf}, {"power_target": -.1},
    {"power_target": math.nan}, {"power_mu": 0.}, {"power_mu": -1.},
    {"power_mu": math.inf}, {"trace_pre_tau": 0.},
    {"learning_rule": "triplet"}, {"dynamics_version": 1, "integration_substeps": 1},
])
def test_invalid_power_law_parameters(kwargs):
    with pytest.raises(ValueError):
        PowerLawConfig(**kwargs).validate()


def test_triplet_checkpoints_keep_the_original_schema():
    for version, steps in [(1, 1), (2, 8)]:
        config = ReferenceConfig(n_input=3, n_exc=2, incoming_sum=1.,
                                 dynamics_version=version, integration_substeps=steps)
        saved = config.state_config()
        assert "learning_rule" not in saved and not any(k.startswith("power_") for k in saved)
        assert ReferenceConfig.from_dict(saved) == config
        assert not hasattr(ReferenceNetwork(config), "pre_trace")


def test_zero_learning_rate_matches_frozen_updates():
    c = PowerLawConfig(n_input=3, n_exc=2, incoming_sum=1., power_eta=0., power_target=0.)
    net = ReferenceNetwork(c)
    net.delays[:] = 0
    net.v_e[:] = 0.
    frozen = copy.deepcopy(net)
    tape = np.ones((3, c.n_input), dtype=bool)
    assert net.advance(tape, learn=True)[0].sum() == 2
    frozen.advance(tape, learn=False)
    assert frozen.state_digest() == net.state_digest()


def test_power_law_is_post_only_and_frozen_events_still_advance_traces():
    config = PowerLawConfig(n_input=3, n_exc=2, incoming_sum=1., power_eta=2.,
                            power_mu=.5, power_target=.5, weight_max=.8)
    net = ReferenceNetwork(config)
    net.weights[:] = .4
    net.weights[2, 0] = config.weight_max
    before = net.weights.copy()
    fired = np.array([True, False])
    net.power_post(fired, 1., learn=False)
    assert net.last_post[0] == 1.
    net.power_pre(np.array([0]), 2., learn=False)
    net.power_pre(np.array([0]), 3., learn=True)
    assert net.pre_trace[0, 0] == pytest.approx(1. + math.exp(-1 / config.trace_pre_tau))
    np.testing.assert_array_equal(net.ge_e, [.8, 0.])
    net.power_post(fired, 4., learn=False)
    np.testing.assert_array_equal(net.weights, before)
    net.power_post(fired, 5., learn=True)
    # Potentiation and depression clip. At w_max the multiplicative factor vanishes.
    np.testing.assert_array_equal(net.weights[:, 0], [.8, 0., .8])
    np.testing.assert_array_equal(net.weights[:, 1], before[:, 1])
    net.reset_transients()
    assert not net.pre_trace.any()


def test_power_law_matches_full_arrival_history_across_rest_and_checkpoint(tmp_path):
    # Force periodic postsynaptic spikes, making their times independent of
    # the plastic weights. Every fifth internal tick ends in a spike.
    c = PowerLawConfig(n_input=3, n_exc=2, incoming_sum=1., input_delay_max=2.,
                       integration_substeps=4, dt=.5, rest_ms=1., refractory_e=.5,
                       threshold_e=-200., trace_pre_tau=1.5, power_eta=.03,
                       power_mu=.4, power_target=.35)
    net = ReferenceNetwork(c)
    net.delays[:] = [[0, 2], [1, 3], [3, 0]]
    net.weights[:] = [[.2, .5], [.3, .7], [.8, .4]]
    tape = np.array([[1, 0, 1], [1, 1, 0], [1, 1, 0], [1, 0, 1],
                     [0, 0, 0], [0, 0, 0],  # Two outer steps of rest.
                     [0, 1, 1], [1, 0, 1], [0, 0, 0]], dtype=bool)
    expected = net.weights.copy()
    times = (1 + np.arange(0, len(tape) * 4, 5)) * (c.dt / 4)
    for i, j in np.ndindex(expected.shape):
        arrivals = (np.flatnonzero(tape[:, i]) + net.delays[i, j]) * c.dt
        for end in times:
            # The next interval's arrivals can share a timestamp with this
            # endpoint, but they have not been transmitted yet.
            x = sum(math.exp((a - end) / c.trace_pre_tau) for a in arrivals if a < end)
            w = expected[i, j]
            expected[i, j] = w + c.power_eta * (x - c.power_target) * (c.weight_max - w)**c.power_mu

    uninterrupted = copy.deepcopy(net)
    counts, _, _ = uninterrupted.advance(tape, learn=True, adapt=True)
    np.testing.assert_array_equal(counts, [len(times)] * 2)
    np.testing.assert_allclose(uninterrupted.weights, expected, rtol=1e-14)

    net.advance(tape[:4], learn=True, adapt=True)
    assert net.pending_times.size and np.any(net.pre_trace > 1)
    net.save(tmp_path / "model", {"position": 4})
    restored = ReferenceNetwork.load(tmp_path / "model", {"position": 4})
    assert restored.config == c and restored.state_digest() == net.state_digest()
    restored.rest(learn=True, adapt=True)
    restored.advance(tape[6:], learn=True, adapt=True)
    assert restored.state_digest() == uninterrupted.state_digest()
