"""Resume training with the expanded readout and a fixed validation cohort."""

import numpy as np
import pytest

from examples import mnist_power_batch as batch
from examples import mnist_power_continue as continuation
from examples import mnist_power_curve as curve
from examples import mnist_power_curve_report as report
from examples import mnist_power_holdout as holdout
from examples import mnist_power_labels as labels
from examples import mnist_power_law as pilot
from examples.training_checkpoint import atomic_json, directory_digest
from tests.test_mnist_power_labels import comparison, inputs, parent, study, tiny_study


@pytest.fixture
def sources(tmp_path, comparison, monkeypatch):
    first, _, current, _, calibration = comparison
    labels.run(*comparison)
    held = tmp_path / "holdout"
    monkeypatch.setattr(holdout, "_fingerprint", labels._fingerprint)
    holdout.run(current, calibration, held, per_class=2)
    return first, current, calibration, held


def test_continue_from_exact_model_with_expanded_calibration(tmp_path, sources, inputs):
    first, current, calibration, held = sources
    raw, _, _ = inputs
    _, early, _ = curve.load_plan(first)
    old, previous, old_digest = curve.load_plan(current)
    model, cursor = curve.restore(current, old, old_digest, 3, 60)
    expected = pilot.read(held / "summary.json")
    before = [directory_digest(path) for path in sources]
    output = tmp_path / "continued"
    continuation.make_plan(*sources, output, extra_per_class=2, save_every=5, score_every=10)
    plan, rows, digest = curve.load_plan(output)
    assert plan["parent_sha256"] == old_digest
    assert plan["calibration_sha256"] == pilot.sha(calibration / "plan.json")
    assert plan["holdout_summary_sha256"] == pilot.sha(held / "summary.json")
    assert plan["start"] == 60 and plan["checkpoints"] == [65, 70, 75, 80]
    assert plan["milestones"] == [70, 80]
    resumed, progress = curve.restore(output, plan, digest, 3, 60)
    assert resumed.state_digest() == model.state_digest()
    assert progress == dict(cursor, plan_sha256=digest)
    assert plan["baseline"]["3"]["predictions"] == expected["predictions"][1][0]
    for key in ("ids", "X", "y"):
        combined = np.concatenate((early["train_" + key], early["extra_" + key]))
        np.testing.assert_array_equal(rows["train_" + key], combined)
    np.testing.assert_array_equal(rows["validation_ids"], pilot.read(held / "plan.json")["ids"])
    used = set(np.concatenate([previous[name + "_ids"] for name in ("train", "extra", "excluded", "validation")]))
    assert set(rows["excluded_ids"]) == used - set(rows["train_ids"])
    ids = np.concatenate([rows[name + "_ids"] for name in ("train", "extra", "excluded", "validation")])
    assert len(set(ids)) == len(ids) and 0 <= ids.min() <= ids.max() < 60000
    for part in ("validation", "extra"):
        ids = rows[part + "_ids"]
        np.testing.assert_array_equal(rows[part + "_X"], raw.data[ids])
        np.testing.assert_array_equal(rows[part + "_y"], raw.target[ids])
        np.testing.assert_array_equal(np.bincount(rows[part + "_y"]), np.full(10, 2))

    _, progress = batch.train(output, 3)
    assert progress["completed"] == 80
    report.score(output)
    points = report.summarize(output)["points"]
    assert points["60"]["mean_accuracy"] == expected["mean_accuracy"][1]
    for n in (70, 80):
        folder = curve.sample_path(output, 3, n)
        assert set(pilot.read(folder / "score.json")["results"]["budgets"]) == {"30"}
        with np.load(folder / "responses.npz") as responses:
            np.testing.assert_array_equal(responses["readout_ids"], rows["train_ids"])
            np.testing.assert_array_equal(responses["validation_ids"], rows["validation_ids"])
    assert before == [directory_digest(path) for path in sources]


def test_continue_rejects_changed_baseline_or_cached_spikes(tmp_path, sources, inputs):
    _, _, calibration, held = sources
    output = tmp_path / "rejected"
    raw = inputs[0]
    row = pilot.read(held / "plan.json")["ids"][0]
    raw.data[row, 0] ^= 1
    with pytest.raises(ValueError, match="Held-out MNIST rows"):
        continuation.make_plan(*sources, output, extra_per_class=2)
    raw.data[row, 0] ^= 1
    path = held / "summary.json"
    original = path.read_bytes()
    summary = pilot.read(path)
    predictions = summary["predictions"][1][0]
    predictions[0] = (predictions[0] + 1) % 10
    atomic_json(path, summary)
    with pytest.raises(ValueError, match="Expanded baseline"):
        continuation.make_plan(*sources, output, extra_per_class=2)
    path.write_bytes(original)
    for path in (held / "seed_3.npz", calibration / "seed_3.npz"):
        original = path.read_bytes()
        path.write_bytes(original + b"changed")
        with pytest.raises(ValueError, match="Changed response cache"):
            continuation.make_plan(*sources, output, extra_per_class=2)
        path.write_bytes(original)
    assert not output.exists()
