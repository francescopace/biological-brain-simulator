"""Replay of unlabeled control pools at matched recruitment boundaries."""

import json

import numpy as np
import pytest

from examples import lif_control_patterns as controls
from examples.lif_recruitment import Window
from examples.mnist_paper_reference import PowerLawConfig, poisson_tape


CONFIG = PowerLawConfig(n_input=4, incoming_sum=1.)
EVENT = {"position": 81, "candidates": 6, "added": 2}


@pytest.mark.parametrize("arm", ["single", "pixels", "groups"])
def test_common_pool_and_training_order_ties(arm, monkeypatch):
    seed, start = 1, 71
    order = np.random.default_rng([seed, start, 912]).permutation(10)[:6]
    assert order[0] >= 5 and (order < 5).sum() == 3
    # Each half has a distinct motif. The first draw is in the second
    # half, so processing in permutation order would reverse the two groups.
    images = np.zeros((10, 4), dtype=np.uint8)
    images[:5, :2] = images[5:, 2:] = [[255, 200 + i * 10] for i in range(5)]
    images.flags.writeable = False
    seen = []

    def record(image, config, *, seed, attempt=0):
        seen.append((seed.entropy, attempt))
        return poisson_tape(image, config, seed=seed, attempt=attempt)

    monkeypatch.setattr(controls, "poisson_tape", record)
    found, stats = controls.patterns(arm, images, seed, start, EVENT, CONFIG)
    assert json.loads(json.dumps(stats)) == {
        "positions": (start + order).tolist(), "pool": 6, "fallbacks": 0}
    assert all(x.dtype == np.float64 and x.shape == (4,) for x in found)
    assert not any(np.shares_memory(x, images) for x in found)
    if arm == "single":
        np.testing.assert_array_equal(found, images[order[:2]])
        assert not seen
        return

    features = []
    for i in sorted(order):
        vector = images[i].astype(float)
        if arm == "groups":
            key = np.random.SeedSequence([seed, 0, start + int(i), 0])
            vector = poisson_tape(images[i], CONFIG, seed=key).sum(axis=0, dtype=float)
        features.append(vector / np.linalg.norm(vector))
    expected_calls = [([seed, 0, start + i, 0], 0) for i in sorted(order)]
    assert seen == (expected_calls if arm == "groups" else [])
    np.testing.assert_array_equal(found, [np.mean(features[:3], 0), np.mean(features[3:], 0)])
    imprinted = Window.imprint(np.full((4, 2), .25), found, CONFIG.weight_max)
    np.testing.assert_allclose(imprinted.sum(axis=0), 1.)


@pytest.mark.parametrize("arm", ["pixels", "groups"])
def test_shortage_uses_distinct_features_in_draw_order(arm):
    images = np.array([[255, 125, 0, 0], [0, 0, 180, 240], [0, 0, 0, 255]])
    event = {"position": 74, "candidates": 2, "added": 2}
    found, stats = controls.patterns(arm, images, 13, 71, event, CONFIG)
    assert stats["fallbacks"] == 2 and len(set(stats["positions"])) == 2
    for pattern, pos in zip(found, stats["positions"], strict=True):
        vector = images[pos - 71]
        if arm == "groups":
            vector = poisson_tape(vector, CONFIG, seed=[13, 0, pos, 0]).sum(0, dtype=float)
        np.testing.assert_array_equal(pattern, vector / np.linalg.norm(vector))


def test_keep_valid_group_before_filling_shortage():
    images = np.array([[0, 0, 255, 0]] * 3 + [[255, 0, 0, 0]])
    event = {"position": 75, "candidates": 4, "added": 2}
    found, stats = controls.patterns("pixels", images, 1, 71, event, CONFIG)
    assert stats["fallbacks"] == 1
    np.testing.assert_array_equal(found[0], [0., 0., 1., 0.])
    np.testing.assert_array_equal(found[1], images[stats["positions"][0] - 71] / 255.)


def test_silent_features_never_reach_imprint(monkeypatch):
    images = np.arange(1, 5)[:, None] * np.ones((4, 4))

    def sparse(image, config, *, seed):
        return np.array([[image[0] == 3, False, False, False]])

    monkeypatch.setattr(controls, "poisson_tape", sparse)
    event = {"position": 75, "candidates": 4, "added": 1}
    found, stats = controls.patterns("groups", images, 1, 71, event, CONFIG)
    np.testing.assert_array_equal(found, [[1., 0., 0., 0.]])
    assert stats["fallbacks"] == 1
    with pytest.raises(ValueError, match="nonzero"):
        controls.patterns("groups", images, 1, 71, dict(event, added=2), CONFIG)


@pytest.mark.parametrize("count", [0, 6])
def test_zero_births_record_pool_without_replaying_tapes(count, monkeypatch):
    monkeypatch.setattr(controls, "poisson_tape", lambda *a, **k: pytest.fail("unexpected replay"))
    event = dict(EVENT, candidates=count, added=0)
    found, stats = controls.patterns("groups", np.ones((10, 4)), 1, 71, event, CONFIG)
    assert found == [] and stats["fallbacks"] == 0
    assert stats["pool"] == len(stats["positions"]) == count


@pytest.mark.parametrize("change", [
    {"arm": "guided"}, {"start": -1}, {"seed": True}, {"event": {}},
    {"event": dict(EVENT, position=80)}, {"event": dict(EVENT, candidates=11)},
    {"event": dict(EVENT, added=7)}, {"event": dict(EVENT, candidates=-1)},
    {"event": dict(EVENT, added=2.)}, {"images": np.ones((10, 2, 2))},
    {"images": np.ones((10, 3))}, {"images": np.zeros((10, 4))},
    *({"images": np.full((10, 4), x)} for x in (-1, 256, np.inf, np.nan)),
])
def test_invalid_window_or_event(change):
    args = dict(arm="single", images=np.ones((10, 4)), seed=1, start=71, event=EVENT, config=CONFIG)
    with pytest.raises(ValueError):
        controls.patterns(**(args | change))
