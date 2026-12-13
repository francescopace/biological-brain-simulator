"""Small controlled checks of the repeated-exposure study without real digits."""

import copy

import numpy as np
import pytest

from examples import mnist_refine as study, mnist_refine_score as score
from examples.mnist_paper_reference import PowerLawConfig, ReferenceNetwork


def test_repeated_sample_excludes_calibration_validation_and_test():
    data = dict(train_ids=np.arange(5000), extra_ids=np.arange(5000, 30000),
                validation_ids=np.arange(30000, 35000))
    selected = study.draw(data)
    np.testing.assert_array_equal(selected, study.draw(data))
    assert len(set(selected)) == study.REPEATS
    assert set(data["extra_ids"][selected]) <= set(range(5000, 30000))
    for forbidden in (0, 30000, 60000):
        data["extra_ids"][0] = forbidden
        with pytest.raises(ValueError, match="disjoint"):
            study.draw(data)


def test_selectivity_uses_spike_shape_and_handles_silence():
    counts = np.array([[0, 1, 0, 1], [0, 1, 0, 1], [0, 1, 4, 0], [0, 1, 0, 0]])
    expected = [0., 0., 1., 2 - np.sqrt(2)]
    np.testing.assert_allclose(study.sparsity(counts), expected)
    np.testing.assert_allclose(study.sparsity(counts * [0, 4, 3, 10]), expected)
    with pytest.raises(ValueError):
        study.sparsity(-counts)


def test_repulsion_uses_coactive_neighbors_simultaneously_and_bounds_weights():
    weights = np.array([[.7, .65, .05], [.3, .4, .1], [.0, .0, .8]])
    saved = weights.copy()
    nearest, similarity = study.neighbors(weights)
    assert nearest[:2].tolist() == [1, 0]
    assert study.repel(weights, nearest, np.array([3, 0, 0]), 1.) == 0
    np.testing.assert_array_equal(weights, saved)
    assert study.repel(weights, nearest, np.array([3, 1, 0]), 1.) == 2
    assert study.neighbors(weights)[1][0] < similarity[0]
    np.testing.assert_allclose(np.linalg.norm(weights, axis=0), np.linalg.norm(saved, axis=0))
    np.testing.assert_array_equal(weights[:, 2], saved[:, 2])
    swapped = saved[:, [1, 0]].copy()
    study.repel(swapped, np.array([1, 0]), np.array([1, 3]), 1.)
    np.testing.assert_array_equal(swapped, weights[:, [1, 0]])
    with pytest.raises(ValueError, match="nonempty"):
        study.neighbors(np.zeros_like(weights))


def test_amplification_uses_only_selected_net_changes():
    weights = np.array([[.95, .4, .05], [.45, .2, .4]])
    study.amplify(weights, np.array([0, 2]), np.array([[.8, .2], [.4, .7]]), 1.)
    np.testing.assert_allclose(weights, [[1., .4, 0.], [.5, .2, .1]])


def test_standard_state_matches_pilot_and_interventions_replay(tmp_path, monkeypatch):
    monkeypatch.delenv("BRAIN_NATIVE_LIF", raising=False)
    monkeypatch.setattr(study, "WIDTH", 8)
    monkeypatch.setattr(study, "REPEATS", 6)
    monkeypatch.setattr(study, "BLOCK", 2)
    cfg = PowerLawConfig(n_input=8, n_exc=8, incoming_sum=1., threshold_e=-120.,
                         min_spikes=1, presentation_ms=2., rest_ms=1., refractory_e=.5,
                         integration_substeps=2)
    seed = 301
    parent = ReferenceNetwork(cfg, seed=seed)
    parent.normalize()
    baseline = parent.state_digest()
    control = copy.deepcopy(parent)
    images = np.random.default_rng(42).integers(50, 256, (6, 8))
    train = np.eye(8)
    for i, image in enumerate(images):
        study.pilot.present({"power_law": control}, image, seed, study.vote.CHECKPOINT + i, False)
    (tmp_path / "plan.json").write_text("{}")
    digest = study.pilot.sha(tmp_path / "plan.json")
    study.train(tmp_path, digest, seed, parent, train, images)
    saved = {arm: study.restore(tmp_path, digest, seed, arm) for arm in study.ARMS}
    assert control.state_digest() == saved["standard"].state_digest()
    assert baseline == parent.state_digest()
    assert all(0 <= n.weights.min() <= n.weights.max() <= 1 for n in saved.values())
    folder = tmp_path / "seed_301"
    events = score.audit(folder, parent, train)
    assert events["attempts"] == len(images) and events["targeted"] >= 2
    assert events["repelled"] == 8 * len(images) and events["amplified"] > 0
    with pytest.raises(ValueError, match="Unexpected continuation"):
        study.restore(tmp_path, "wrong", seed, "standard")
    with (folder / "train.npz").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="training counts"):
        score.audit(folder, parent, train)


def test_screen_requires_consistent_advantage_against_both_controls():
    truth = np.arange(10)

    def row(n):
        predictions = truth.copy()
        predictions[n:] = -1
        return dict(predictions=predictions.tolist(), similarity=0., sparsity=0., purity=0.,
                    active=1, mean_spikes=1., weight_delta=0.)
    trials = [dict(original=row(1), standard=row(2), specialization=row(8), adaptive=row(8))
              for _ in range(3)]
    assert score.compare(trials, truth)["selected"] == "specialization"
    trials[1]["specialization"] = row(2)
    assert score.compare(trials, truth)["selected"] == "adaptive"
    trials[0]["original"] = row(9)
    assert score.compare(trials, truth)["selected"] is None
