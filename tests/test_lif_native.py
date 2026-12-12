"""CPU v2 backend checks. Run python -m examples.build_lif for parity tests."""

import copy
from unittest.mock import patch

import numpy as np
import pytest

from examples import lif_native
from examples.mnist_paper_reference import (
    PowerLawConfig, ReferenceConfig, ReferenceNetwork, poisson_tape,
)


@pytest.fixture
def kernel():
    if not lif_native.library_path().is_file():
        pytest.skip("Optional native LIF kernel not built")


def _same_state(expected, actual):
    assert set(vars(expected)) == set(vars(actual))
    for k, x in vars(expected).items():
        y = getattr(actual, k)
        if isinstance(x, np.ndarray):
            assert y.dtype == x.dtype
            # Vectorized NumPy and scalar libm can round exp/pow differently.
            # Spike decisions, firing timestamps and event ordering must agree.
            if x.dtype == np.float64 and k not in ("last_post", "last_pre", "last_inh"):
                np.testing.assert_allclose(x, y, rtol=2e-13, atol=1e-12, err_msg=k)
            else:
                np.testing.assert_array_equal(x, y, err_msg=k)
        else:
            assert x == y, k


def _compare(reference, native, tape, monkeypatch, **options):
    before = tape.copy()
    monkeypatch.delenv("BRAIN_NATIVE_LIF", raising=False)
    ref = reference.advance(tape, **options)
    monkeypatch.setenv("BRAIN_NATIVE_LIF", "1")
    with patch.object(lif_native, "advance", wraps=lif_native.advance) as call:
        got = native.advance(tape, **options)
        call.assert_called_once()
    np.testing.assert_array_equal(before, tape)
    for i in (0, 1):
        np.testing.assert_array_equal(got[i], ref[i])
    np.testing.assert_allclose(got[2], ref[2], rtol=2e-13, atol=1e-12)
    _same_state(reference, native)


@pytest.mark.parametrize("config", [ReferenceConfig, PowerLawConfig])
@pytest.mark.parametrize("learn,adapt", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("dt,steps", [(.5, 1), (.5, 8), (.1, 4)])
def test_chunked_arrivals_state_and_recurrence(kernel, monkeypatch, config, learn, adapt, dt, steps):
    c = config(n_input=8, n_exc=3, incoming_sum=4., dt=dt, integration_substeps=steps,
               input_delay_max=2., presentation_ms=15., rest_ms=3.)
    model = ReferenceNetwork(c, seed=7)
    model.normalize()
    model.reset_transients()
    model.ge_e[:] = [80., 35., 7.]
    model.gi_i[2] = 4.
    model.delays[0, 0] = 3
    model.pending_i[2] = True
    model.pending_e[1] = True
    accelerated = copy.deepcopy(model)
    weights = model.weights.copy()
    tape = np.random.default_rng(42).random((100, 16))[:, ::2] < .6
    tape = np.repeat(tape, 2, axis=1)[:, ::2]  # Also exercise a strided tape.
    tape[0, 0] = True
    for part in (tape[:1], tape[1:2], tape[2:17], tape[17:], np.zeros((25, 8), bool)):
        _compare(model, accelerated, part, monkeypatch, learn=learn, adapt=adapt)
    assert np.any(model.last_inh > 0) and np.any(model.last_post > 0)
    assert bool(np.any(model.weights != weights)) == learn
    assert bool(np.any(model.theta != c.theta_initial)) == adapt


@pytest.mark.parametrize("config", [ReferenceConfig, PowerLawConfig])
def test_full_size_mnist_presentation_and_rest(kernel, monkeypatch, config):
    c = config()
    network = ReferenceNetwork(c, seed=301)
    network.normalize()
    optimized = copy.deepcopy(network)
    raw = np.zeros(784)
    raw[:130] = 220.
    tape = poisson_tape(raw, c, seed=300)
    _compare(network, optimized, tape, monkeypatch, learn=True, adapt=True)
    assert network.pending_times.size > 0
    assert np.any(network.last_post > 0)
    _compare(network, optimized, np.zeros((300, 784), bool), monkeypatch, learn=True, adapt=True)
    assert not network.pending_times.size


@pytest.mark.parametrize("mu", [.2, .5, 1.])
def test_power_law_clips_and_resumes_pending_state(kernel, monkeypatch, tmp_path, mu):
    c = PowerLawConfig(n_input=3, n_exc=2, incoming_sum=1., input_delay_max=2.,
                       power_mu=mu, power_target=.5, power_eta=3., weight_max=.8)
    original = ReferenceNetwork(c)
    original.v_e[:] = 0.
    original.weights[:] = [[.2, .4], [.2, .4], [.8, .8]]
    original.delays[:] = [[0, 0], [3, 2], [1, 3]]
    native = copy.deepcopy(original)
    _compare(original, native, np.ones((1, 3), bool), monkeypatch, learn=True, adapt=True)
    np.testing.assert_array_equal(native.weights, [[.8, .8], [0., 0.], [.8, .8]])
    assert native.pending_times.size > 0
    native.save(tmp_path / "checkpoint", {"n": 1})
    restored = ReferenceNetwork.load(tmp_path / "checkpoint", {"n": 1})
    assert restored.state_digest() == native.state_digest()
    _compare(original, restored, np.ones((20, 3), bool), monkeypatch, learn=True, adapt=True)


@pytest.mark.parametrize("fault", ["wrong dtype", "alias", "negative delay", "pending index",
                                   "pending timestamp", "strides", "read only", "incomplete"])
def test_invalid_state_rejected_before_native_mutation(monkeypatch, fault):
    model = ReferenceNetwork(PowerLawConfig(n_input=8, n_exc=3, incoming_sum=4.))
    if fault == "wrong dtype":
        model.theta = model.theta.astype(np.float32)
    elif fault == "alias":
        model.last_pre = model.weights
    elif fault == "negative delay":
        model.delays[0, 0] = -1
    elif fault == "pending index":
        model.pending_times = np.array([3])
        model.pending_synapses = np.array([24])
    elif fault == "pending timestamp":
        model.pending_times = np.array([-1])
        model.pending_synapses = np.array([0])
    elif fault == "strides":
        model.v_e = model.v_e[::-1]
    elif fault == "read only":
        model.pre_trace.flags.writeable = False
    elif fault == "incomplete":
        model.last_pre = model.last_pre[:-1]
    monkeypatch.setattr(lif_native, "_load", lambda: None)
    before = model.state_digest()
    with pytest.raises(ValueError):
        lif_native.advance(model, np.ones((2, 8), bool))
    assert before == model.state_digest()


def test_explicit_native_request_without_kernel_fails(monkeypatch, tmp_path):
    model = ReferenceNetwork(PowerLawConfig(n_input=8, n_exc=3, incoming_sum=4.))
    monkeypatch.setenv("BRAIN_NATIVE_LIF", "1")
    before = model.state_digest()
    monkeypatch.setattr(lif_native, "library_path", lambda: tmp_path / "missing.so")
    lif_native._load.cache_clear()
    with pytest.raises(RuntimeError, match="examples.build_lif"):
        model.advance(np.ones((2, 8), bool))
    assert model.state_digest() == before and not list(tmp_path.iterdir())


def test_legacy_and_instrumented_networks_keep_numpy(monkeypatch):
    class Observed(ReferenceNetwork):
        pass
    monkeypatch.setenv("BRAIN_NATIVE_LIF", "1")
    monkeypatch.setattr(lif_native, "advance", lambda *a, **k: pytest.fail("unexpected native dispatch"))
    legacy = ReferenceNetwork(ReferenceConfig(n_input=8, n_exc=3, incoming_sum=4.,
                                               dynamics_version=1, integration_substeps=1))
    legacy.advance(np.zeros((1, 8), bool))
    Observed(ReferenceConfig(n_input=8, n_exc=3, incoming_sum=4.)).advance(np.zeros((1, 8), bool))
