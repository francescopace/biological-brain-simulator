import json

import numpy as np
import pytest

from examples import mnist_vote as vote
from examples.mnist_paper_reference import class_average_predictions


def test_purity_and_fisher_only_use_calibration_counts():
    labels = np.repeat(np.arange(10), 2)
    spikes = np.zeros((20, 3), int)
    spikes[:4, 0] = [1, 3, 0, 1]
    spikes[:, 1] = 2
    preferred, gains = vote.weights(spikes, labels)
    np.testing.assert_array_equal(preferred, [0, 0, -1])
    np.testing.assert_allclose(gains["purity"], [.8, .1, 0])
    # Between-class variance of [2, .5, 0, ...] is .3625.
    # The ten within-class variances average .125.
    np.testing.assert_allclose(gains["fisher"], [2.9, 0, 0])
    for name in gains:
        np.testing.assert_allclose(vote.weights(5 * spikes, labels)[1][name], gains[name])


def test_weights_normalize_within_digit_and_exclude_unresponsive_neurons():
    preferred = [0, 0, 1, -1]
    spikes = np.array([[8, 0, 5, 100], [0, 0, 0, 1], [1, 9, 4, 0]])
    np.testing.assert_array_equal(vote.predict(spikes, preferred, [.9, .1, .2, 1]), [0, -1, 1])
    np.testing.assert_array_equal(vote.predict(spikes, preferred, np.zeros(4)), [1, -1, 0])


def test_equal_votes_reproduce_the_reference_including_silence():
    rng = np.random.default_rng(42)
    labels = np.tile(np.arange(10), 3)
    spikes = rng.integers(0, 10, (30, 25))
    spikes[:, 0] = 0
    test = rng.integers(0, 10, (12, 25))
    test[1] = 0
    expected, choices, _ = class_average_predictions(spikes, labels, test)
    np.testing.assert_array_equal(vote.predict(test, choices, np.ones(25)), expected)
    results = vote.ballots(spikes, labels, test, vote.CANDIDATES)
    np.testing.assert_array_equal(results["equal"], expected)
    assert all(v[1] == -1 for v in results.values())


def test_invalid_counts_and_incomplete_calibration_are_rejected():
    with pytest.raises(ValueError):
        vote.weights(np.ones((9, 3)), np.arange(9))
    with pytest.raises(ValueError):
        vote.weights(np.ones((11, 3)), np.r_[np.arange(10), 0])
    with pytest.raises(ValueError):
        vote.predict(np.ones((5, 3)), [0, 0, 1], [1, -1, 0])
    with pytest.raises(ValueError):
        vote.predict(np.ones((5, 3)), [0, 0, 1], [1, np.nan, 0])


def test_comparison_counts_abstentions_and_pairs_the_same_rows():
    truth = np.arange(10)
    baseline = truth.copy()
    baseline[3] = -1
    rows = [dict(equal=baseline, purity=truth), dict(equal=truth, purity=truth)]
    report = vote.compare(rows, truth)
    assert report["equal"]["confusion"][3][-1] == 1
    gain = report["purity"]["minus_equal"]
    assert gain["seed_gains_pp"] == [10, 0]
    assert not gain["registered_positive_criterion_met"]
    with pytest.raises(ValueError):
        vote.compare([dict(equal=[2])], truth)


def test_publish_preserves_an_existing_plan(tmp_path):
    p = tmp_path / "nested" / "selection.json"
    original = {"candidate": "purity"}
    digest = vote.publish(p, original)
    assert vote.publish(p, original) == digest
    with pytest.raises(ValueError, match="differs"):
        vote.publish(p, {"candidate": "fisher"})
    assert json.loads(p.read_bytes()) == original


def test_cached_responses_are_bound_to_plan_and_input_order(tmp_path, monkeypatch):
    class Model:
        config = type("Config", (), {"n_exc": 2})

        @staticmethod
        def state_digest():
            return "abc"

    def fake(model, images, ids, seed):
        return images, images, np.ones(len(ids), int)

    monkeypatch.setattr(vote.lif_frozen, "frozen_responses", fake)
    monkeypatch.setattr(vote, "frozen_responses", fake)
    ids, images = np.arange(5), np.arange(10).reshape(5, 2)
    args = (tmp_path / "cache.npz", Model(), images)
    np.testing.assert_array_equal(vote.responses(*args, ids, 301, "lock"), images)
    with pytest.raises(ValueError, match="Mismatched"):
        vote.responses(*args, ids[::-1], 301, "lock")
    with pytest.raises(ValueError, match="Mismatched"):
        vote.responses(*args, ids, 301, "different")
    with pytest.raises(ValueError, match="changed"):
        vote.responses(*args, ids, 301, "lock", "wrong")
