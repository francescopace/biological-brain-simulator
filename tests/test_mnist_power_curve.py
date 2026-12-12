"""Extend a synthetic pilot through a second, disjoint block of training rows."""

import shutil

import numpy as np
import pytest

from examples import mnist_power_confirmation as confirmation
from examples import mnist_power_curve as curve
from examples import mnist_power_curve_report as report
from examples import mnist_power_extend as extend
from examples import mnist_power_law as pilot
from examples import mnist_power_normalization as normalization
from examples import mnist_power_rate as rate
from examples import mnist_power_validation as validation
from examples.mnist_paper_reference import ReferenceNetwork
from examples.training_checkpoint import atomic_json, directory_digest
from tests.test_mnist_power_pilot import tiny_study


@pytest.fixture
def inputs(tmp_path, tiny_study):
    raw, source, data = tiny_study
    normalized, lower, heldout = (tmp_path / d for d in ("normalized", "lower", "heldout"))
    pilot.run(source, 3, False)
    normalization.run(source, normalized, 3)
    rate.run(source, normalized, lower, 3, eta=.001)
    validation.run(source, lower, heldout, per_class=2)
    return raw, data, (source, lower, heldout)


def test_curve_excludes_both_validation_sets_and_keeps_calibration_fixed(tmp_path, inputs):
    raw, data, sources = inputs
    _, rates, heldout = sources
    output = tmp_path / "curve"
    with np.load(heldout / "cohort.npz") as cohort:
        validation_ids = cohort["ids"]
    blocked = np.r_[data["train_ids"], data["validation_ids"], validation_ids]
    # Force the first choices for each digit to duplicate blocked pixels.
    rng = np.random.default_rng(20261216)
    duplicates = np.concatenate([
        rng.permutation(np.setdiff1d(np.arange(d, 60000, 10), blocked))[:5]
        for d in range(10)
    ])
    raw.data[duplicates] = raw.data[blocked]
    curve.make_plan(*sources, output, extra_per_class=3, interval=12)
    plan, rows, digest = curve.load_plan(output)
    assert plan["start"] == 20 and plan["milestones"] == [32, 44, 50]
    for key in ("train_ids", "train_y", "train_X"):
        np.testing.assert_array_equal(rows[key], data[key])
    np.testing.assert_array_equal(rows["validation_ids"], validation_ids)
    np.testing.assert_array_equal(rows["excluded_ids"], data["validation_ids"])
    extra = rows["extra_ids"]
    assert not np.intersect1d(extra, np.r_[blocked, duplicates]).size
    assert np.unique(extra).size == 30 and 0 <= extra.min() <= extra.max() < 60000
    np.testing.assert_array_equal(rows["extra_X"], raw.data[extra])
    np.testing.assert_array_equal(rows["extra_y"], raw.target[extra])
    np.testing.assert_array_equal(np.bincount(rows["extra_y"]), np.full(10, 3))

    original = pilot.read(rates / "seed_3" / "summary.json")
    anchor = ReferenceNetwork.load(rates / "seed_3" / "checkpoint", original["metadata"])
    saved, _ = curve.restore(output, plan, digest, 3, 20)
    assert saved.config.power_eta == .001 and saved.state_digest() == anchor.state_digest()
    with np.load(heldout / "3-lower_rate.npz") as old:
        np.testing.assert_array_equal(plan["baseline"]["3"]["predictions"], old["predictions"])


def test_curve_resumes_at_off_interval_checkpoint_without_replaying_rows(tmp_path, inputs, monkeypatch):
    _, _, sources = inputs
    full, split = tmp_path / "full", tmp_path / "split"
    curve.make_plan(*sources, full, extra_per_class=2, interval=7)
    shutil.copytree(full, split)
    expected, progress = curve.train(full, 3)
    _, data, _ = curve.load_plan(full)
    seen = []
    present = pilot.present

    def observe(nets, image, seed, position, normalize_power):
        assert list(nets) == ["power_law"] and not normalize_power
        seen.append((position, image.copy()))
        return present(nets, image, seed, position, normalize_power)

    monkeypatch.setattr(pilot, "present", observe)
    _, partial = curve.train(split, 3, stop_after=29)
    assert partial["completed"] == 29
    with pytest.raises(FileExistsError, match="resume"):
        curve.train(split, 3)
    with pytest.raises(ValueError, match="stop"):
        curve.train(split, 3, resume=True, stop_after=28)
    resumed, final = curve.train(split, 3, resume=True)
    assert final == progress and final["completed"] == 40
    assert resumed.state_digest() == expected.state_digest()
    assert resumed.step_count == final["attempts"] * 6
    assert [pos for pos, _ in seen] == list(range(20, 40))
    np.testing.assert_array_equal(np.unique([image for _, image in seen], axis=0),
                                  np.unique(data["extra_X"], axis=0))
    for completed in (27, 34, 40):
        assert curve.sample_path(split, 3, completed).is_dir()


def test_curve_rejects_changed_validation_or_training_data(tmp_path, inputs):
    raw, _, sources = inputs
    output = tmp_path / "curve"
    curve.make_plan(*sources, output, extra_per_class=1)
    with pytest.raises(ValueError, match="Unplanned"):
        curve.train(output, 4)
    with (output / "data.npz").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="curve data"):
        curve.train(output, 3)
    with np.load(sources[2] / "cohort.npz") as rows:
        raw.data[rows["ids"][0], 0] ^= 1
    with pytest.raises(ValueError, match="MNIST rows"):
        curve.make_plan(*sources, tmp_path / "invalid", extra_per_class=1)


def test_frozen_curve_reuses_exact_labels_and_scores_each_checkpoint(tmp_path, inputs):
    _, data, sources = inputs
    output = tmp_path / "curve"
    curve.make_plan(*sources, output, extra_per_class=1, interval=6)
    curve.train(output, 3)
    with pytest.raises(ValueError, match="Unknown curve checkpoint"):
        report.score(output, completed=25)
    report.score(output, completed=26)
    with pytest.raises(ValueError, match="Missing score"):
        report.summarize(output)
    report.score(output, workers=2)
    summary = report.summarize(output)
    assert list(summary["points"]) == ["20", "26", "30"]
    start = summary["points"]["20"]
    with np.load(sources[2] / "cohort.npz") as cohort:
        for n in (26, 30):
            folder = curve.sample_path(output, 3, n)
            point = summary["points"][str(n)]
            with np.load(folder / "responses.npz") as rows:
                np.testing.assert_array_equal(rows["readout_ids"], data["train_ids"])
                np.testing.assert_array_equal(rows["validation_ids"], cohort["ids"])
            counts = np.asarray(point["confusion"])
            np.testing.assert_array_equal(counts.sum(axis=1), np.full(10, 2))
            assert point["mean_accuracy"] == counts.trace() / 20
            diff = (point["mean_accuracy"] - start["mean_accuracy"]) * 100
            assert point["minus_start"]["mean_gain_pp"] == pytest.approx(diff)
    with (curve.sample_path(output, 3, 30) / "responses.npz").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="Changed spike cache"):
        report.summarize(output)


def test_two_extensions_keep_labels_and_exclude_all_previous_training_rows(tmp_path, inputs):
    _, _, sources = inputs
    source = tmp_path / "curve"
    curve.make_plan(*sources, source, extra_per_class=1)
    previous, progress = curve.train(source, 3)
    report.score(source)
    _, original, _ = curve.load_plan(source)
    blocked = set(original["excluded_ids"])
    for start in (30, 40):
        _, old, parent_digest = curve.load_plan(source)
        blocked.update(old["extra_ids"])
        saved = pilot.read(curve.sample_path(source, 3, start) / "score.json")
        before = directory_digest(source)
        output = tmp_path / f"after_{start}"
        extend.make_plan(source, output, extra_per_class=1, interval=6)
        plan, rows, digest = curve.load_plan(output)
        assert plan["parent_sha256"] == parent_digest
        assert plan["start"] == start and plan["milestones"] == [start + 6, start + 10]
        assert plan["baseline"]["3"]["predictions"] == saved["results"]["budgets"]["20"]["predictions"]
        restored, cursor = curve.restore(output, plan, digest, 3, start)
        assert restored.state_digest() == previous.state_digest()
        assert cursor["attempts"] == progress["attempts"]
        for key in ("train_ids", "train_y", "train_X", "validation_ids", "validation_y", "validation_X"):
            np.testing.assert_array_equal(rows[key], original[key])
        assert set(rows["excluded_ids"]) == blocked
        assert not set(rows["extra_ids"]) & (blocked | set(rows["train_ids"]) | set(rows["validation_ids"]))
        assert len(set(rows["extra_ids"])) == 10 and rows["extra_ids"].max() < 60000
        np.testing.assert_array_equal(np.bincount(rows["extra_y"]), np.ones(10))

        previous, progress = curve.train(output, 3)
        assert progress["completed"] == start + 10
        report.score(output)
        replay = report.summarize(output)
        assert replay["points"][str(start)]["mean_accuracy"] == saved["results"]["budgets"]["20"]["accuracy"]
        for point in plan["milestones"]:
            folder = curve.sample_path(output, 3, point)
            assert set(pilot.read(folder / "score.json")["results"]["budgets"]) == {"20"}
            with np.load(folder / "responses.npz") as responses:
                np.testing.assert_array_equal(responses["readout_ids"], original["train_ids"])
                np.testing.assert_array_equal(responses["validation_ids"], original["validation_ids"])
        assert directory_digest(source) == before
        source = output


def test_extension_requires_replayable_final_scores(tmp_path, inputs):
    raw, _, sources = inputs
    source = tmp_path / "curve"
    curve.make_plan(*sources, source, extra_per_class=1, interval=6)
    curve.train(source, 3)
    report.score(source, completed=26)
    with pytest.raises(ValueError, match="Missing score"):
        extend.make_plan(source, tmp_path / "missing", extra_per_class=1)
    report.score(source, completed=30)
    _, rows, _ = curve.load_plan(source)
    index = rows["extra_ids"][0]
    raw.data[index, 0] ^= 1
    with pytest.raises(ValueError, match="MNIST rows"):
        extend.make_plan(source, tmp_path / "changed", extra_per_class=1)
    raw.data[index, 0] ^= 1
    path = curve.sample_path(source, 3, 30) / "score.json"
    saved = pilot.read(path)
    predictions = saved["results"]["budgets"]["20"]["predictions"]
    predictions[0] = (predictions[0] + 1) % 10
    atomic_json(path, saved)
    with pytest.raises(ValueError, match="predictions"):
        extend.make_plan(source, tmp_path / "corrupted", extra_per_class=1)
    assert not any((tmp_path / name).exists() for name in ("missing", "changed", "corrupted"))


def test_confirmation_reuses_assignments_and_excludes_both_training_blocks(tmp_path, inputs):
    _, _, sources = inputs
    old, new, output = (tmp_path / key for key in ("first", "second", "confirmed"))
    curve.make_plan(*sources, old, extra_per_class=1)
    curve.train(old, 3)
    report.score(old)
    extend.make_plan(old, new, extra_per_class=1)
    confirmation.run(old, new, output, per_class=2, baseline_only=True)
    assert not (output / "summary.json").exists()
    _, data, _ = curve.load_plan(new)
    ids = pilot.read(output / "plan.json")["ids"]
    assert len(set(ids)) == 20
    for key in ("train", "extra", "validation", "excluded"):
        assert not set(ids) & set(data[key + "_ids"])
    with pytest.raises(ValueError, match="study changed"):
        confirmation.run(old, new, output, per_class=2, split_seed=42)
    curve.train(new, 3)
    report.score(new)
    results = confirmation.run(old, new, output, per_class=2, workers=2)
    for i, (path, n) in enumerate(((old, 30), (new, 40))):
        stored = pilot.read(curve.sample_path(path, 3, n) / "score.json")
        assignments = np.asarray(stored["results"]["budgets"]["20"]["assignments"])
        membership = (assignments[:, None] == np.arange(10)).astype(int)
        with np.load(output / f"seed_3_{n}.npz") as cache:
            np.testing.assert_array_equal(cache["fresh_ids"], ids)
            scores = (cache["fresh_spikes"] @ membership) / np.maximum(membership.sum(0), 1)
            pred = np.where(scores.max(axis=1) > 0, scores.argmax(axis=1), -1)
            np.testing.assert_array_equal(pred, results["predictions"][i][0])
            assert results["mean_accuracy"][i] == np.mean(pred == cache["fresh_y"])
