"""Expand only the calibration labels on the final, frozen checkpoint."""

import numpy as np
import pytest

from examples import lif_frozen
from examples import mnist_paper_reference as reference
from examples import mnist_power_batch as batch
from examples import mnist_power_curve as curve
from examples import mnist_power_curve_report as report
from examples import mnist_power_holdout as holdout
from examples import mnist_power_labels as labels
from examples import mnist_power_law as pilot
from examples.mnist_replication_summary import paired_effect
from examples.training_checkpoint import atomic_json, directory_digest
from tests.test_mnist_power_batch import inputs, parent, study, tiny_study


@pytest.fixture
def comparison(tmp_path, parent, study, monkeypatch):
    if not lif_frozen.library_path().is_file():
        monkeypatch.setattr(labels, "_fingerprint", lambda: {"backend": "reference"})
        monkeypatch.setattr(lif_frozen, "frozen_responses", reference.frozen_responses)
    batch.train(study, 3)
    report.score(study)
    second, confirmation = parent
    return tmp_path / "first", second, study, confirmation, tmp_path / "labels"


def test_nested_budgets_reproduce_baseline_and_rescore_both_cohorts(comparison, inputs):
    first, _, current, confirmed, output = comparison
    before = [directory_digest(path) for path in comparison[:-1]]
    result = labels.run(*comparison, workers=1)
    assert result == pilot.read(output / "summary.json")
    assert result["budgets"] == [20, 30] and result["seeds"] == [3]
    assert before == [directory_digest(path) for path in comparison[:-1]]

    raw, _, _ = inputs
    _, early, _ = curve.load_plan(first)
    plan, rows, digest = curve.load_plan(current)
    model, _ = curve.restore(current, plan, digest, 3, 60)
    folder = curve.sample_path(current, 3, 60)
    base = pilot.read(folder / "score.json")["results"]["budgets"]["20"]
    assert result["validation"]["predictions"][0][0] == base["predictions"]
    assert result["assignments"][0][0] == base["assignments"]
    held = np.asarray(pilot.read(confirmed / "plan.json")["ids"])
    with np.load(output / "seed_3.npz") as cache:
        np.testing.assert_array_equal(cache["ids"], early["extra_ids"])
        np.testing.assert_array_equal(cache["y"], early["extra_y"])
        for prefix, ids in (("", early["extra_ids"]), ("confirmation_", held)):
            spikes, _, attempts = reference.frozen_responses(model, raw.data[ids], ids, seed=100003)
            np.testing.assert_array_equal(cache[prefix + "spikes"], spikes)
            np.testing.assert_array_equal(cache[prefix + "attempts"], attempts)

    train_ids = np.r_[rows["train_ids"], early["extra_ids"]]
    train, _, _ = reference.frozen_responses(model, raw.data[train_ids], train_ids, seed=100003)
    for key, ids in (("validation", rows["validation_ids"]), ("confirmation", held)):
        spikes, _, _ = reference.frozen_responses(model, raw.data[ids], ids, seed=100003)
        expected = [reference.class_average_predictions(train[:k], raw.target[train_ids[:k]], spikes)
                    for k in (20, 30)]
        predictions = np.asarray([[pred] for pred, _, _ in expected])
        y = raw.target[ids].astype(int)
        hits = predictions == y
        assert result[key]["predictions"] == predictions.tolist()
        assert result[key]["mean_accuracy"] == hits.mean((1, 2)).tolist()
        assert result[key]["per_seed"] == hits.mean(2).tolist()
        assert result[key]["gain"] == paired_effect(hits[1].astype(int) - hits[0], y)
        assert result["assignments"][0] == [assigned.tolist() for _, assigned, _ in expected]
        assert result["changed_assignments"] == [np.count_nonzero(expected[0][1] != expected[1][1])]


def test_calibration_replays_without_inference_and_checks_cache(comparison, monkeypatch):
    output = comparison[-1]
    # The tiny network normally ties every class. Make one extra row decisive.
    _, early, _ = curve.load_plan(comparison[0])
    target = early["extra_ids"][early["extra_y"] == 7].item()

    def responses(model, images, ids, *, seed):
        spikes, volts, attempts = reference.frozen_responses(model, images, ids, seed=seed)
        spikes[ids == target] += 10
        return spikes, volts, attempts

    monkeypatch.setattr(lif_frozen, "frozen_responses", responses)
    monkeypatch.setattr(labels, "frozen_responses", responses)
    result = labels.run(*comparison)
    assert result["changed_assignments"] == [3]
    for key in ("validation", "confirmation"):
        old, new = result[key]["predictions"]
        assert old != new and set(new[0]) == {7}
        assert result[key]["gain"]["wins_per_seed"] == [2]
        assert result[key]["gain"]["losses_per_seed"] == [2]
    monkeypatch.setattr(lif_frozen, "frozen_responses", lambda *a, **kw: pytest.fail("Replayed inference"))
    assert labels.run(*comparison) == result
    path = output / "seed_3.npz"
    with np.load(path) as cache:
        arrays = dict(cache)
    arrays["confirmation_spikes"][0, 0] += 1
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="response cache"):
        labels.run(*comparison)
    # A partial run has no summary yet. The cache must still be self-verifying.
    (output / "summary.json").rename(output / "previous.json")
    with pytest.raises(ValueError, match="response cache"):
        labels.run(*comparison)


def test_rejects_unrelated_source_and_changed_confirmation(comparison, inputs):
    _, second, current, confirmed, output = comparison
    with pytest.raises(ValueError, match="consecutive"):
        labels.run(second, second, current, confirmed, output)
    path = confirmed / "plan.json"
    plan = pilot.read(path)
    row = plan["ids"][0]
    raw, _, _ = inputs
    raw.data[row, 0] ^= 1
    with pytest.raises(ValueError, match="Confirmation cohort"):
        labels.run(*comparison)
    raw.data[row, 0] ^= 1
    plan["ids"].reverse()
    atomic_json(path, plan)
    with pytest.raises(ValueError, match="confirmation plan"):
        labels.run(*comparison)
    assert not output.exists()


def test_new_cohort_uses_fixed_assignments_and_no_previous_images(comparison, inputs, monkeypatch):
    _, _, current, _, output = comparison
    result = labels.run(*comparison)
    held = output / "holdout"
    monkeypatch.setattr(holdout, "_fingerprint", labels._fingerprint)
    monkeypatch.setattr(labels, "class_average_predictions", lambda *a: pytest.fail("Refitted assignments"))
    before = directory_digest(current)
    report = holdout.run(current, output, held, per_class=2)
    assert before == directory_digest(current)
    ids = np.asarray(pilot.read(held / "plan.json")["ids"])
    _, rows, _ = curve.load_plan(current)
    for part in ("train", "extra", "excluded", "validation"):
        assert not np.intersect1d(ids, rows[part + "_ids"]).size
    y = inputs[0].target[ids].astype(int)
    np.testing.assert_array_equal(np.bincount(y), np.full(10, 2))
    with np.load(held / "seed_3.npz") as responses:
        spikes = responses["spikes"]
    for i, assigned in enumerate(result["assignments"][0]):
        membership = (np.asarray(assigned)[:, None] == np.arange(10)).astype(int)
        scores = spikes @ membership / np.maximum(1, membership.sum(0))
        pred = np.where(scores.max(1) > 0, scores.argmax(1), -1)
        assert report["predictions"][i] == [pred.tolist()]
        assert report["mean_accuracy"][i] == (pred == y).mean()
    monkeypatch.setattr(lif_frozen, "frozen_responses", lambda *a, **kw: pytest.fail("Replayed inference"))
    assert holdout.run(current, output, held, per_class=2) == report
    with pytest.raises(ValueError, match="plan changed"):
        holdout.run(current, output, held, per_class=2, split_seed=33)
    with (held / "seed_3.npz").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="responses changed"):
        holdout.run(current, output, held, per_class=2)
