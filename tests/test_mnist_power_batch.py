"""Sparse evaluation, recovery, and parity with the standard curve scorer."""

import shutil

import numpy as np
import pytest

from examples import lif_frozen
from examples import mnist_power_batch as batch
from examples import mnist_power_confirmation as confirmation
from examples import mnist_power_curve as curve
from examples import mnist_power_curve_report as report
from examples import mnist_power_extend as extend
from examples import mnist_power_fast as fast
from examples import mnist_power_law as pilot
from examples.training_checkpoint import atomic_json
from tests.test_mnist_power_curve import inputs
from tests.test_mnist_power_pilot import tiny_study


@pytest.fixture
def parent(tmp_path, inputs):
    _, _, sources = inputs
    first, second, confirmed = (tmp_path / d for d in ("first", "second", "confirmed"))
    curve.make_plan(*sources, first, extra_per_class=1)
    curve.train(first, 3)
    report.score(first)
    extend.make_plan(first, second, extra_per_class=1)
    curve.train(second, 3)
    report.score(second)
    confirmation.run(first, second, confirmed, per_class=2)
    return second, confirmed


@pytest.fixture
def study(tmp_path, parent):
    output = tmp_path / "study3"
    batch.make_plan(*parent, output, extra_per_class=2, save_every=5, score_every=10)
    return output


def test_batch_keeps_calibration_and_reserves_confirmation(parent, study):
    source, confirmed = parent
    _, previous, digest = curve.load_plan(source)
    plan, rows, _ = curve.load_plan(study)
    assert plan["parent_sha256"] == digest
    assert plan["confirmation_sha256"] == pilot.sha(confirmed / "plan.json")
    assert plan["checkpoints"] == [45, 50, 55, 60]
    assert plan["milestones"] == [50, 60]
    for part in ("train", "validation"):
        for key in ("ids", "X", "y"):
            np.testing.assert_array_equal(rows[part + "_" + key], previous[part + "_" + key])
    blocked = set(pilot.read(confirmed / "plan.json")["ids"])
    blocked.update(previous["excluded_ids"])
    blocked.update(previous["extra_ids"])
    assert set(rows["excluded_ids"]) == blocked
    assert not set(rows["extra_ids"]) & (blocked | set(rows["train_ids"]) | set(rows["validation_ids"]))
    np.testing.assert_array_equal(np.bincount(rows["extra_y"]), np.full(10, 2))


def test_batch_requires_valid_schedule_and_matching_confirmed_rows(tmp_path, parent):
    output = tmp_path / "rejected"
    with pytest.raises(ValueError, match="interval"):
        batch.make_plan(*parent, output, save_every=3, score_every=5)
    path = parent[1] / "plan.json"
    changed = pilot.read(path)
    changed["ids"][0] = changed["ids"][1]
    atomic_json(path, changed)
    with pytest.raises(ValueError, match="confirmation"):
        batch.make_plan(*parent, output)
    assert not output.exists()


def test_checkpoint_only_resume_matches_uninterrupted_model(tmp_path, study):
    standard = shutil.copytree(study, tmp_path / "standard")
    full, progress = curve.train(standard, 3)
    curve.train(study, 3, stop_after=45)
    with pytest.raises(FileExistsError, match="resume"):
        batch.train(study, 3)
    with pytest.raises(ValueError, match="Unplanned"):
        fast.score(study, completed=45)
    resumed, cursor = batch.train(study, 3, resume=True)
    assert resumed.state_digest() == full.state_digest()
    assert cursor == progress
    assert batch.train(study, 3, resume=True)[1] == cursor
    report.score(study)
    assert list(report.summarize(study)["points"]) == ["40", "50", "60"]
    for n in (45, 55):
        folder = curve.sample_path(study, 3, n)
        assert (folder / "metadata.json").is_file()
        assert not (folder / "responses.npz").exists()
        assert not (folder / "score.json").exists()
    curve.sample_path(study, 3, 45).rename(tmp_path / "missing")
    with pytest.raises(ValueError, match="checkpoint"):
        batch.train(study, 3, resume=True)


@pytest.mark.skipif(not lif_frozen.library_path().is_file(), reason="Build examples.lif_frozen first")
def test_frozen_scoring_matches_standard_cache_and_detects_changes(tmp_path, study):
    batch.train(study, 3)
    standard = shutil.copytree(study, tmp_path / "standard")
    report.score(standard)
    fast.score(study, workers=2)
    assert report.summarize(study) == report.summarize(standard)
    assert len(fast.check(study, 3, rows=4)["row_ids"]) == 4
    for n in (50, 60):
        folder = curve.sample_path(study, 3, n)
        cache = folder / "responses.npz"
        assert pilot.read(folder / "frozen.json")["cache_sha256"] == pilot.sha(cache)
        with np.load(cache) as actual, np.load(curve.sample_path(standard, 3, n) / "responses.npz") as expected:
            assert set(actual.files) == set(expected.files)
            for key in actual.files:
                np.testing.assert_array_equal(actual[key], expected[key])
    with cache.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="Changed spike cache"):
        fast.score(study, completed=60)
