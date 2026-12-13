"""Verify continuation, independent block shuffles and paired MNIST validation."""

from functools import partial

import numpy as np
import pytest

from examples import mnist_compact as compact
from examples import mnist_compact_summary as report
from examples import mnist_power_curve as curve, mnist_power_law as pilot
from examples.mnist_paper_reference import PowerLawConfig, ReferenceNetwork
from examples.training_checkpoint import atomic_json


@pytest.mark.parametrize("seed", [301, 302, 303])
def test_order_matches_each_independent_curve_extension(seed):
    ids = np.asarray(list(compact.block_order(seed, compact.BLOCKS))) + 5000
    expected = []
    for start, count in [(5000, 5000), (10000, 10000), (20000, 10000)]:
        expected.extend(start + np.random.default_rng([seed, start]).permutation(count))
    np.testing.assert_array_equal(ids, expected)
    np.testing.assert_array_equal(np.sort(ids), np.arange(5000, 30000))


@pytest.fixture
def samples(monkeypatch):
    monkeypatch.setattr(compact, "START", 4)
    monkeypatch.setattr(compact, "END", 10)
    monkeypatch.setattr(report, "START", 4)

    def rows(name, start, end):
        ids = np.arange(start, end)
        return {name + "_ids": ids, name + "_X": ids[:, None].astype(float), name + "_y": ids % 3}

    first = {**rows("train", 0, 2), **rows("extra", 2, 4)}
    blocks = [rows("extra", i, i+2) for i in (4, 6, 8)]
    blocks[-1].update(**rows("train", 0, 4), **rows("validation", 10, 14), excluded_ids=[4, 5, 6, 7, 15])
    return first, blocks


def test_dataset_preserves_calibration_and_validation(samples):
    first, blocks = samples
    merged = compact.dataset(first, blocks)
    np.testing.assert_array_equal(merged["extra_ids"], np.arange(4, 10))
    np.testing.assert_array_equal(merged["excluded_ids"], [15])
    plan = dict(eta=.001, seeds=[3], parents=["hash"], milestones=[report.END])
    small = (plan, merged, "small")
    other = (plan, blocks[-1], "hash")
    report._validate_pair(small, other)
    with pytest.raises(ValueError, match="Unrelated"):
        report._validate_pair(small, (plan, blocks[-1], "wrong"))
    changed = dict(merged, validation_y=merged["validation_y"][::-1])
    with pytest.raises(ValueError, match="validation data"):
        report._validate_pair((plan, changed, "small"), other)


@pytest.mark.parametrize("field, value", [("extra_ids", 0), ("extra_ids", 60000), ("extra_X", 10)])
def test_dataset_rejects_repeated_ids_test_rows_or_duplicate_pixels(samples, field, value):
    first, blocks = samples
    blocks[0][field][0] = value
    with pytest.raises(ValueError, match="distinct|Duplicate"):
        compact.dataset(first, blocks)


def test_dataset_rejects_reordered_calibration(samples):
    first, blocks = samples
    first["train_ids"] = first["train_ids"][::-1]
    with pytest.raises(ValueError, match="calibration"):
        compact.dataset(first, blocks)


def test_resume_keeps_global_attempt_keys_and_state_across_blocks(tmp_path, monkeypatch):
    monkeypatch.delenv("BRAIN_NATIVE_LIF", raising=False)
    monkeypatch.setattr(compact, "START", 4)
    monkeypatch.setattr(compact, "BLOCKS", (4, 7, 10, 14))
    monkeypatch.setattr(compact, "PowerLawConfig", partial(
        PowerLawConfig, n_input=8, incoming_sum=1., threshold_e=-120., min_spikes=1,
        presentation_ms=2., rest_ms=1., refractory_e=.5, integration_substeps=2))
    cfg = compact.PowerLawConfig(power_eta=.001, n_exc=200)
    model = ReferenceNetwork(cfg, seed=3)
    model.normalize()
    images = np.random.default_rng(42).integers(50, 256, (14, 8))
    attempts = 0
    for i, image in enumerate(images[:4]):
        attempts += pilot.present({"power_law": model}, image, 3, i, False)[0]
    np.savez_compressed(tmp_path / "data.npz", extra_X=images[4:])
    plan = dict(seeds=[3], start=4, blocks=list(compact.BLOCKS), checkpoints=[6, 9, 14],
                backend=pilot.backend(), numpy=np.__version__, sources={}, eta=.001,
                baseline={"3": dict(state=model.state_digest())}, data_sha256=pilot.sha(tmp_path / "data.npz"))
    atomic_json(tmp_path / "plan.json", plan)
    cursor = dict(plan_sha256=pilot.sha(tmp_path / "plan.json"), seed=3, completed=4, attempts=attempts)
    model.save(curve.sample_path(tmp_path, 3, 4), cursor)
    for start, end in [(4, 7), (7, 10), (10, 14)]:
        order = np.random.default_rng([3, start]).permutation(end-start)
        for pos, index in enumerate(order, start=start):
            attempts += pilot.present({"power_law": model}, images[start+index], 3, pos, False)[0]
    with pytest.raises(ValueError, match="Unplanned"):
        compact.train(tmp_path, 3, stop_after=8)
    compact.train(tmp_path, 3, stop_after=6)
    with pytest.raises(FileExistsError, match="resume"):
        compact.train(tmp_path, 3, stop_after=14)
    resumed, end = compact.train(tmp_path, 3, resume=True, stop_after=14)
    assert resumed.state_digest() == model.state_digest()
    assert end == dict(cursor, completed=14, attempts=attempts)
    curve.sample_path(tmp_path, 3, 9).rename(tmp_path / "missing")
    with pytest.raises(ValueError, match="checkpoint"):
        compact.train(tmp_path, 3, resume=True, stop_after=14)


def test_summary_replays_both_widths_and_rejects_an_unrelated_cache(tmp_path, monkeypatch):
    """Two tiny synthetic studies use the real training-state and spike cache formats."""
    monkeypatch.delenv("BRAIN_NATIVE_LIF", raising=False)
    monkeypatch.setattr(report, "START", 10)
    monkeypatch.setattr(report, "END", 20)
    monkeypatch.setattr(report, "PowerLawConfig", partial(
        PowerLawConfig, n_input=8, incoming_sum=1., threshold_e=-120., min_spikes=1,
        presentation_ms=2., rest_ms=1., refractory_e=.5, integration_substeps=2))
    data = {}
    for pos, part in enumerate(("train", "validation")):
        data[part + "_ids"] = np.arange(10) + 10*pos
        data[part + "_y"] = np.arange(10)
        data[part + "_X"] = np.random.default_rng(pos).integers(50, 256, (10, 8))
    parent = None
    for width in (400, 200):
        root = tmp_path / str(width)
        root.mkdir()
        np.savez_compressed(root / "data.npz", **data)
        plan = dict(backend=pilot.backend(), numpy=np.__version__, sources={}, parents=[parent], seeds=[3],
                    eta=.001, data_sha256=pilot.sha(root / "data.npz"), start=10, milestones=[20])
        atomic_json(root / "plan.json", plan)
        parent = pilot.sha(root / "plan.json")
        model = ReferenceNetwork(report.PowerLawConfig(n_exc=width, power_eta=.001), seed=3)
        model.step_count = 20 * curve._steps(model)
        cursor = dict(plan_sha256=parent, seed=3, completed=20, attempts=20)
        folder = curve.sample_path(root, 3, 20)
        model.save(folder, cursor)
        report.score_checkpoint(root, plan, data, parent, 3, 20)
    result = report.summarize(tmp_path / "200", tmp_path / "400")
    assert result["complete"] and result["pair_attempt_reduction"] == .5
    expected = result["fixed200"]["mean_accuracy"] - result["fixed400"]["mean_accuracy"]
    assert result["paired"]["mean_gain_pp"] == pytest.approx(100 * expected)
    with (folder / "responses.npz").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="Changed spike cache"):
        report.summarize(tmp_path / "200", tmp_path / "400")
