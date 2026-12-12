"""Guards for training-only, nested spike readouts across LIF checkpoints."""

import hashlib

import numpy as np
import pytest

from examples import mnist_power_readout as readout
from examples.mnist_paper_reference import PowerLawConfig, ReferenceNetwork


@pytest.fixture
def trial(tmp_path):
    c = PowerLawConfig(n_input=3, n_exc=11, incoming_sum=1., presentation_ms=1.,
                       min_spikes=1, threshold_e=-200.)
    data = {}
    rng = np.random.default_rng(42)
    for name, ids in (("train", rng.permutation(40)), ("validation", rng.permutation(10) + 40)):
        data[name + "_ids"] = ids
        data[name + "_y"] = ids % 10
        data[name + "_X"] = np.column_stack((ids % 10, ids, 255 - ids))
    return ReferenceNetwork(c), data, tmp_path / "output" / "responses.npz"


def test_nested_budgets_reuse_largest_readout_in_training_order(trial, monkeypatch):
    network, data, cache = trial
    calls = []

    def simulate(net, images, ids, *, seed):
        assert seed == 100301
        np.testing.assert_array_equal(images[:, 1], ids)
        calls.append(ids.copy())
        spikes = np.eye(11, dtype=int)[images[:, 0]]
        return spikes, np.full_like(spikes, np.nan, dtype=float), np.full(len(ids), 2)

    monkeypatch.setattr(readout, "frozen_responses", simulate)
    result = readout.evaluate(network, data, [1, 2, 3], seed=301, cache=cache)
    assert len(calls) == 2
    # Drop only the last occurrence of each digit in the shuffled training rows.
    last = [np.flatnonzero(data["train_y"] == i)[-1] for i in range(10)]
    np.testing.assert_array_equal(calls[0], np.delete(data["train_ids"], last))
    np.testing.assert_array_equal(calls[1], data["validation_ids"])
    assert result["validation_mean_spikes"] == 1.
    assert result["readout_extra_attempts"] == 30
    assert result["validation_extra_attempts"] == 10
    assert result["cache_sha256"] == hashlib.sha256(cache.read_bytes()).hexdigest()
    for n in (10, 20, 30):
        budget = result["budgets"][str(n)]
        assert budget["accuracy"] == 1.
        assert budget["assignments"] == list(range(10)) + [-1]
        assert budget["unassigned"] == 1
        assert budget["low_support"] == (11 if n <= 20 else 1)

    # Re-score smaller subsets from the same largest cache. No new simulations.
    reduced = readout.evaluate(network, data, [1, 3], seed=301, cache=cache)
    assert len(calls) == 2
    assert reduced["budgets"] == {k: result["budgets"][k] for k in ("10", "30")}
    changed = dict(data, validation_y=(data["validation_y"] + 1) % 10)
    other = readout.evaluate(network, changed, [3], seed=301, cache=cache.with_name("other.npz"))
    assert other["budgets"]["30"]["accuracy"] == 0.
    assert other["budgets"]["30"]["predictions"] == result["budgets"]["30"]["predictions"]


def test_frozen_network_and_cache_consistency(trial):
    network, data, cache = trial
    before = network.state_digest()
    result = readout.evaluate(network, data, [1], seed=201, cache=cache)
    assert network.state_digest() == before
    assert result == readout.evaluate(network, data, [1], seed=201, cache=cache)
    with pytest.raises(ValueError, match="identity"):
        readout.evaluate(network, data, [1], seed=202, cache=cache)
    with pytest.raises(ValueError, match="identity"):
        readout.evaluate(network, data, [2], seed=201, cache=cache)
    with pytest.raises(ValueError, match="identity"):
        readout.evaluate(network, dict(data, train_X=data["train_X"] - 1), [1], seed=201, cache=cache)
    with np.load(cache, allow_pickle=False) as archive:
        arrays = dict(archive)
    arrays["validation_spikes"][0, 0] += 1
    np.savez_compressed(cache, **arrays)
    with pytest.raises(ValueError, match="integrity"):
        readout.evaluate(network, data, [1], seed=201, cache=cache)
    network.theta[0] += 1
    with pytest.raises(ValueError, match="identity"):
        readout.evaluate(network, data, [1], seed=201, cache=cache)


@pytest.mark.parametrize("budgets", [[], [0], [1, 1], [2, 1], [5]])
def test_invalid_budgets_fail_before_simulation(trial, budgets):
    network, data, cache = trial
    with pytest.raises(ValueError):
        readout.evaluate(network, data, budgets, seed=201, cache=cache)
    assert not cache.exists()


@pytest.mark.parametrize("row", [0, -1, 60000])
def test_disjoint_canonical_train_rows_only(trial, row):
    network, data, cache = trial
    data["validation_ids"][0] = row
    with pytest.raises(ValueError, match="canonical training"):
        readout.evaluate(network, data, [1], seed=201, cache=cache)
    assert not cache.exists()
