"""Preserve electrical, synaptic and training state across changes in LIF width."""

from dataclasses import replace

import numpy as np
import pytest

from examples import lif_native
from examples.lif_growth import append_pairs
from examples.mnist_paper_reference import PowerLawConfig, ReferenceConfig, ReferenceNetwork


def model():
    c = PowerLawConfig(n_input=8, n_exc=3, incoming_sum=4., input_delay_max=2., rest_ms=2.)
    n = ReferenceNetwork(c, seed=301)
    n.normalize()
    # Have both immediate and in-flight arrivals, including input and output
    # indices distinct from zero. The first active cell is refractory at birth.
    n.delays[:] = np.arange(24, dtype=np.int32).reshape(8, 3) % 4
    n.v_e[1] = 0.
    n.advance(np.ones((2, 8), bool), learn=True, adapt=True)
    n.pending_i[2] = True
    assert np.any(n.pre_trace) and n.pending_times.size
    assert n.release_e[1] > n.step_count * c.integration_substeps
    return n


def additions():
    # Deliberately non-contiguous and far from the incoming normalization target.
    weights = np.linspace(.002, .02, 32).reshape(8, 4)[:, ::2]
    delays = np.arange(32, dtype=np.int32).reshape(8, 4)[:, ::2] % 3
    theta = np.array([4.2, 9.5, 23.6])[::2]
    return weights, delays, theta


def test_birth_is_pure_and_preserves_every_original_array():
    n = model()
    before = n.state_digest()
    weights, delays, theta = additions()
    grown = append_pairs(n, weights, delays, theta)
    assert grown.config == replace(n.config, n_exc=5)
    assert n.state_digest() == before
    assert grown.step_count == n.step_count
    rest = ReferenceNetwork(grown.config)
    rest.reset_transients()
    for key, old in vars(n).items():
        if not isinstance(old, np.ndarray):
            continue
        actual = getattr(grown, key)
        assert not np.shares_memory(old, actual)
        assert actual.flags.c_contiguous and actual.flags.aligned and actual.flags.writeable
        assert actual.dtype == old.dtype
        if key == "pending_times":
            np.testing.assert_array_equal(actual, old)
        elif key == "pending_synapses":
            original = np.unravel_index(old, n.weights.shape)
            np.testing.assert_array_equal(np.unravel_index(actual, grown.weights.shape), original)
        else:
            assert actual[..., :3].tobytes() == old.tobytes(), key
            if key not in ("weights", "delays", "theta"):
                np.testing.assert_array_equal(actual[..., 3:], getattr(rest, key)[..., 3:])
    np.testing.assert_array_equal(grown.weights[:, 3:], weights)
    np.testing.assert_array_equal(grown.delays[:, 3:], delays)
    np.testing.assert_array_equal(grown.theta[3:], theta)
    assert not np.allclose(grown.weights[:, 3:].sum(0), grown.config.incoming_sum)
    digest = grown.state_digest()
    weights[:] = 0.
    delays[:] = 0
    theta[:] = 0.
    assert grown.state_digest() == digest


def test_old_pending_events_are_not_cloned_into_new_columns():
    n = model()
    n.pending_i[:] = False
    grown = append_pairs(n, *additions())
    # No new source spikes. All old deliveries have to reach the original
    # synapses, and every new input trace must stay at the silent sentinel.
    tape = np.zeros((5, 8), dtype=bool)
    n.advance(tape)
    grown.advance(tape)
    assert not grown.pending_times.size
    np.testing.assert_array_equal(grown.last_pre[:, :3], n.last_pre)
    np.testing.assert_array_equal(grown.pre_trace[:, :3], n.pre_trace)
    np.testing.assert_array_equal(grown.last_pre[:, 3:], -1e15)
    np.testing.assert_array_equal(grown.pre_trace[:, 3:], 0.)
    np.testing.assert_array_equal(grown.ge_e[3:], 0.)
    # Empty queues are legal for another birth.
    again = append_pairs(grown, *additions())
    assert again.config.n_exc == 7 and not again.pending_synapses.size
    np.testing.assert_array_equal(again.weights[:, :5], grown.weights)


@pytest.mark.parametrize("native", [False, True])
def test_checkpoint_continuation_and_learning_after_growth(tmp_path, monkeypatch, native):
    if native and not lif_native.library_path().is_file():
        pytest.skip("Optional native LIF kernel not built")
    monkeypatch.delenv("BRAIN_NATIVE_LIF", raising=False)
    n = model()
    initial = n.state_digest()
    weights, delays, theta = additions()
    weights[:] = .8
    grown = append_pairs(n, weights, delays, theta)
    grown.save(tmp_path / "grown", {"width": 5})
    resumed = ReferenceNetwork.load(tmp_path / "grown", {"width": 5})
    assert resumed.state_digest() == grown.state_digest()
    tape = np.ones((100, 8), dtype=bool)
    expected = grown.advance(tape, learn=True, adapt=True)
    if native:
        monkeypatch.setenv("BRAIN_NATIVE_LIF", "1")
    actual = resumed.advance(tape, learn=True, adapt=True)
    for left, right in zip(expected[:2], actual[:2]):
        np.testing.assert_array_equal(left, right)
    np.testing.assert_allclose(actual[2], expected[2], rtol=2e-13, atol=1e-12)
    np.testing.assert_allclose(grown.weights, resumed.weights, rtol=2e-13, atol=1e-12)
    assert actual[0][3:].sum() and actual[1][3:].sum()
    assert np.any(resumed.weights[:, 3:] != weights)
    assert n.state_digest() == initial


@pytest.mark.parametrize("which,bad", [
    (0, np.zeros((8, 0))), (0, np.zeros((7, 2))), (0, np.zeros(8)),
    (0, np.ones((8, 2), np.float32)), (0, np.full((8, 2), np.nan)),
    (0, np.full((8, 2), -.1)), (0, np.full((8, 2), 1.1)),
    (1, np.zeros((8, 2))), (1, np.zeros((8, 3), np.int32)), (1, np.full((8, 2), -1, np.int32)),
    (2, np.zeros(3)), (2, np.zeros(2, np.float32)), (2, np.array([1., np.inf])),
])
def test_invalid_additions_preserve_source(which, bad):
    n = model()
    before = n.state_digest()
    args = list(additions())
    args[which] = bad
    with pytest.raises(ValueError):
        append_pairs(n, *args)
    assert n.state_digest() == before


def test_invalid_protocol_or_queue_rejected():
    with pytest.raises(ValueError, match="power-law"):
        append_pairs(ReferenceNetwork(ReferenceConfig(n_input=8, n_exc=3, incoming_sum=4.)), *additions())
    n = model()
    n.pending_synapses[-1] = n.weights.size
    with pytest.raises(ValueError, match="pending"):
        append_pairs(n, *additions())
