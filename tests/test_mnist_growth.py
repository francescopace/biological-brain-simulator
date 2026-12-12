"""Reproducibility and checkpoint boundaries for fixed and growing LIF networks."""

from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

from examples import mnist_growth as growth
from examples import mnist_power_curve as curve
from examples import mnist_power_law as pilot
from examples.mnist_paper_reference import PowerLawConfig, ReferenceNetwork
from examples.training_checkpoint import atomic_json


def test_widths_share_normalized_initial_columns_and_delays():
    config = PowerLawConfig(n_input=8, incoming_sum=1.)
    full = ReferenceNetwork(replace(config, n_exc=400), seed=3)
    full.normalize()
    for width in (100, 200, 400):
        model = growth.initial(config, 3, width)
        assert model.config == replace(config, n_exc=width)
        np.testing.assert_array_equal(model.weights, full.weights[:, :width])
        np.testing.assert_array_equal(model.delays, full.delays[:, :width])
        np.testing.assert_allclose(model.weights.sum(0), config.incoming_sum)
        assert model.weights.flags.c_contiguous and model.delays.flags.c_contiguous
        assert model.state_digest() == growth.initial(config, 3, width).state_digest()
    assert not np.array_equal(growth.initial(config, 4, 400).weights, full.weights)


def test_retry_matches_pilot_state_and_counts_only_presentation_spikes(monkeypatch):
    config = PowerLawConfig(n_input=8, n_exc=100, incoming_sum=3., input_delay_max=1.5,
                            threshold_e=-103.5, min_spikes=75, max_attempts=3, rest_ms=1.,
                            presentation_ms=2., integration_substeps=2, refractory_e=.5)
    expected, actual = [ReferenceNetwork(config, seed=3) for _ in range(2)]
    expected.normalize()
    actual.normalize()
    counts = []
    advance = expected.advance

    def observe(tape, **kwargs):
        exc, inh, volts = advance(tape, **kwargs)
        if len(tape) == round(config.presentation_ms / config.dt):
            counts.append((int(exc.sum()), int(inh.sum())))
        return exc, inh, volts

    monkeypatch.setattr(expected, "advance", observe)
    image = np.arange(120, 248, 16)
    attempts, _ = pilot.present({"power_law": expected}, image, 3, 8, False)
    assert attempts == 2 and 0 < counts[0][0] < config.min_spikes
    observed = []
    window = SimpleNamespace(observe=lambda tape, exc, weights: observed.append(int(exc.sum())))
    assert growth.present(actual, image, 3, 8, window) == (attempts, *np.sum(counts, axis=0))
    assert observed == [counts[0][0]]
    assert actual.state_digest() == expected.state_digest()


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.delenv("BRAIN_NATIVE_LIF", raising=False)
    monkeypatch.setattr(growth, "PowerLawConfig", partial(
        PowerLawConfig, n_input=8, incoming_sum=1., threshold_e=-120., min_spikes=1,
        presentation_ms=2., rest_ms=1., refractory_e=.5, integration_substeps=2))
    path = tmp_path / "source"
    path.mkdir()
    # Training has no access to labels or evaluation images.
    images = np.random.default_rng(42).integers(50, 256, (7, 8))
    np.savez_compressed(path / "data.npz", train_X=images[:3], extra_X=images[3:],
                        train_ids=np.arange(3), extra_ids=np.arange(3, 7), validation_ids=[7])
    atomic_json(path / "plan.json", dict(backend=pilot.backend(), numpy=np.__version__, sources={},
                data_sha256=pilot.sha(path / "data.npz"), seeds=[3], start=3, milestones=[5, 7], eta=.001))
    return path


@pytest.mark.parametrize("arm,width", [("fixed100", 100), ("fixed200", 200), ("fixed400", 400)])
def test_fixed_arms_replay_the_same_two_shuffled_blocks(tmp_path, source, arm, width):
    plan, rows, _ = curve.load_plan(source)
    model, stats = growth.train(source, tmp_path / "fixed", 3, arm)
    expected = growth.initial(growth.PowerLawConfig(power_eta=plan["eta"]), 3, width)
    first = rows["train_X"][np.random.default_rng(3).permutation(3)]
    extra = rows["extra_X"][np.random.default_rng([3, 3]).permutation(4)]
    for pos, image in enumerate(np.vstack((first, extra))):
        pilot.present({"power_law": expected}, image, 3, pos, False)
    assert model.state_digest() == expected.state_digest()
    assert stats["events"] == [] and stats["completed"] == 7
    assert stats["pair_attempts"] == stats["attempts"] * width
    assert stats["pair_examples"] == 7 * width


@pytest.mark.parametrize("row", [0, 3, 60000])
def test_training_rejects_overlapping_or_test_rows(source, tmp_path, row):
    plan, rows, _ = curve.load_plan(source)
    rows["validation_ids"][0] = row
    np.savez_compressed(source / "data.npz", **rows)
    plan["data_sha256"] = pilot.sha(source / "data.npz")
    atomic_json(source / "plan.json", plan)
    with pytest.raises(ValueError, match="disjoint"):
        growth.train(source, tmp_path / "study", 3, "fixed100")


def test_growth_and_matched_random_resume_at_birth_boundaries(tmp_path, source, monkeypatch):
    from examples import lif_recruitment

    class Window:
        # Prescribe two births then one to isolate scheduling from selection.
        def __init__(self):
            self.candidates = []

        def observe(self, tape, exc, weights):
            self.candidates.append(tape)

        def select(self, limit):
            return self.candidates[1:limit + 1]

        def imprint(self, weights, patterns, maximum):
            return weights * .5

    monkeypatch.setattr(lif_recruitment, "Window", Window)
    full, split = tmp_path / "full", tmp_path / "split"
    plan, _, digest = curve.load_plan(source)
    for arm in ("guided", "random"):
        expected, stats = growth.train(source, full, 3, arm)
        first, _ = growth.train(source, split, 3, arm, stop_after=3)
        assert first.config.n_exc == 102
        actual, progress = growth.train(source, split, 3, arm, resume=True)
        assert actual.config.n_exc == 103 and actual.state_digest() == expected.state_digest()
        assert progress == stats
        assert [(e["position"], e["added"]) for e in stats["events"]] == [(3, 2), (5, 1)]
        assert stats["pair_examples"] == 3 * 100 + 2 * 102 + 2 * 103
    for point, added in ((3, 2), (5, 1)):
        guided, a = growth.restore(split, plan, digest, 3, "guided", point)
        random, b = growth.restore(split, plan, digest, 3, "random", point)
        assert a["events"] == b["events"]
        np.testing.assert_array_equal(guided.theta[-added:], random.theta[-added:])
        np.testing.assert_array_equal(guided.delays[:, -added:], random.delays[:, -added:])
        np.testing.assert_array_equal(guided.weights[:, -added:], random.weights[:, -added:] * .5)


def test_resume_rejects_mismatched_protocol_or_clock(source, tmp_path):
    root = tmp_path / "study"
    for seed, arm in ((4, "fixed100"), (3, "other")):
        with pytest.raises(ValueError, match="seed or arm"):
            growth.train(source, root, seed, arm)
    with pytest.raises(ValueError, match="window"):
        growth.train(source, root, 3, "fixed100", stop_after=4)
    growth.train(source, root, 3, "fixed100", stop_after=5)
    with pytest.raises(FileExistsError, match="resume"):
        growth.train(source, root, 3, "fixed100")
    with pytest.raises(ValueError, match="resume position"):
        growth.train(source, root, 3, "fixed100", stop_after=3, resume=True)
    plan, _, _ = curve.load_plan(source)
    with pytest.raises(ValueError, match="protocol"):
        growth.restore(root, plan, "different", 3, "fixed100", 5)
    path = curve.sample_path(root / "fixed100", 3, 5) / "metadata.json"
    changed = pilot.read(path)
    changed["metadata"]["attempts"] += 1
    atomic_json(path, changed)
    with pytest.raises(ValueError, match="clock"):
        growth.train(source, root, 3, "fixed100", resume=True)
