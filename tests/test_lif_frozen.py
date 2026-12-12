"""Frozen LIF v2 parity. Build the optional kernel with python -m examples.lif_frozen."""

import numpy as np
import pytest

from examples import lif_frozen, lif_native
from examples import mnist_paper_reference as ref


@pytest.fixture
def kernel():
    if not lif_frozen.library_path().is_file():
        pytest.skip("Optional frozen LIF kernel not built")


def _compare(actual, expected):
    spikes, voltages, attempts = actual
    np.testing.assert_array_equal(spikes, expected[0])
    np.testing.assert_array_equal(attempts, expected[2])
    np.testing.assert_allclose(voltages, expected[1], rtol=2e-13, atol=1e-12)


@pytest.mark.parametrize("config", [ref.PowerLawConfig, ref.ReferenceConfig])
@pytest.mark.parametrize("dt, substeps", [(.5, 8), (.5, 1), (.1, 2)])
def test_frozen_parity_with_trained_state_and_retries(kernel, monkeypatch, config, dt, substeps):
    monkeypatch.delenv("BRAIN_NATIVE_LIF", raising=False)
    cfg = config(n_input=28, n_exc=5, incoming_sum=14., presentation_ms=25.,
                 rest_ms=1., threshold_e=-61., input_delay_max=5., min_spikes=2,
                 dt=dt, integration_substeps=substeps)
    net = ref.ReferenceNetwork(cfg)
    net.normalize()
    net.reset_transients()
    net.v_e[1] = 0.
    net.advance(np.ones((4, 28), dtype=bool), learn=True, adapt=True)
    assert net.pending_times.size and np.ptp(net.theta) > 0
    before = net.state_digest()
    images = np.random.default_rng(42).integers(50, 256, (3, 28))
    ids = np.array([22, 746, 2])
    original = images.copy()
    expected = ref.frozen_responses(net, images, ids, seed=315)
    assert np.any(expected[2] > 1) and np.any(expected[2] == 1)
    actual = lif_frozen.frozen_responses(net, images, ids, seed=315)
    _compare(actual, expected)
    reverse = lif_frozen.frozen_responses(net, images[::-1], ids[::-1], seed=315)
    for left, right in zip(actual, reverse):
        np.testing.assert_array_equal(left, right[::-1])
    assert net.state_digest() == before
    np.testing.assert_array_equal(images, original)
    np.testing.assert_array_equal(ids, [22, 746, 2])


def test_delayed_events_survive_rest_and_reach_silent_retry(kernel, monkeypatch):
    monkeypatch.delenv("BRAIN_NATIVE_LIF", raising=False)
    c = ref.PowerLawConfig(n_input=8, n_exc=3, incoming_sum=4., presentation_ms=4.,
                           rest_ms=.5, threshold_e=-64., input_delay_max=5.,
                           min_spikes=1, max_attempts=2)
    net = ref.ReferenceNetwork(c)
    net.weights[:] = .9
    net.delays[:] = 9
    # Tick 7 + 9 = 16, the last tick of the second stimulus because the
    # intervening rest advances one tick. No fresh spike enters the retry.
    weak = np.zeros((8, 8), dtype=bool)
    weak[-1] = True
    monkeypatch.setattr(ref, "poisson_tape",
                        lambda image, config, *, seed, attempt: np.zeros_like(weak) if attempt else weak)
    images = np.zeros((1, 8))
    before = net.state_digest()
    expected = ref.frozen_responses(net, images, [67], seed=5)
    assert expected[2].tolist() == [2] and expected[0].tolist() == [[1, 1, 1]]
    _compare(lif_frozen.frozen_responses(net, images, [67], seed=5), expected)
    assert net.state_digest() == before


def test_full_size_matches_general_native_lif(kernel, monkeypatch):
    if not lif_native.library_path().is_file():
        pytest.skip("Optional general LIF kernel not built")
    monkeypatch.setenv("BRAIN_NATIVE_LIF", "1")
    network = ref.ReferenceNetwork(ref.PowerLawConfig(), seed=301)
    network.normalize()
    images = np.zeros((2, 784))
    images[0, :130] = 220.
    images[1, 200:390] = 175.
    ids = [127, 501]
    before = network.state_digest()
    expected = ref.frozen_responses(network, images, ids, seed=100301)
    actual = lif_frozen.frozen_responses(network, images, ids, seed=100301)
    for left, right in zip(actual, expected):
        np.testing.assert_array_equal(left, right)
    assert network.state_digest() == before


def test_retry_limit_does_not_skip_or_mutate(kernel):
    config = ref.PowerLawConfig(n_input=8, n_exc=3, incoming_sum=4.,
                                presentation_ms=2., rest_ms=0., max_attempts=2)
    net = ref.ReferenceNetwork(config)
    before = net.state_digest()
    with pytest.raises(RuntimeError, match="retry"):
        lif_frozen.frozen_responses(net, np.zeros((1, 8)), [5], seed=3)
    assert net.state_digest() == before


@pytest.mark.parametrize("images, ids", [(np.zeros((2, 8)), [1]), (np.zeros((1, 7)), [1]),
                                         (np.full((1, 8), np.nan), [1]), (np.full((1, 8), 256), [1])])
def test_reject_invalid_images(kernel, images, ids):
    net = ref.ReferenceNetwork(ref.PowerLawConfig(n_input=8, n_exc=3, incoming_sum=4.))
    with pytest.raises(ValueError):
        lif_frozen.frozen_responses(net, images, ids, seed=3)


def test_reject_legacy_dynamics():
    c = ref.ReferenceConfig(n_input=8, n_exc=3, incoming_sum=4., dynamics_version=1,
                            integration_substeps=1)
    with pytest.raises(ValueError):
        lif_frozen.frozen_responses(ref.ReferenceNetwork(c), np.ones((1, 8)), [7], seed=4)


@pytest.mark.parametrize("name, transform", [
    ("weights", lambda a: a[:, :-1]),
    ("weights", lambda a: a.astype(np.float32)),
    ("theta", lambda a: np.full_like(a, np.nan)),
    ("delays", lambda a: np.full_like(a, -1)),
    ("delays", lambda a: a.astype(np.int64)),
])
def test_malformed_model_rejected_before_kernel_load(name, transform, monkeypatch):
    net = ref.ReferenceNetwork(ref.PowerLawConfig(n_input=8, n_exc=3, incoming_sum=4.))
    setattr(net, name, transform(getattr(net, name)))
    before = net.state_digest()
    monkeypatch.setattr(lif_frozen, "_load", lambda: pytest.fail("unexpected kernel load"))
    with pytest.raises(ValueError, match=name):
        lif_frozen.frozen_responses(net, np.ones((1, 8)), [0], seed=42)
    assert before == net.state_digest()


def test_missing_library_reports_build_command(monkeypatch, tmp_path):
    net = ref.ReferenceNetwork(ref.PowerLawConfig(n_input=8, n_exc=3, incoming_sum=4.))
    monkeypatch.setattr(lif_frozen, "library_path", lambda: tmp_path / "missing.so")
    lif_frozen._load.cache_clear()
    with pytest.raises(RuntimeError, match="examples.lif_frozen"):
        lif_frozen.frozen_responses(net, np.ones((1, 8)), [0], seed=42)
    assert not list(tmp_path.iterdir())
