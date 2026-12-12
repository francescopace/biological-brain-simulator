"""Small synthetic spike responses for paired growth and capacity comparisons."""

import numpy as np
import pytest

from examples import mnist_growth as growth, mnist_growth_score as report
from examples import mnist_power_fast as fast, mnist_power_law as pilot
from examples.mnist_paper_reference import PowerLawConfig, ReferenceNetwork
from examples.mnist_replication_summary import paired_effect
from examples.training_checkpoint import atomic_json


@pytest.fixture
def study(tmp_path, monkeypatch):
    source, output = tmp_path / "source", tmp_path / "growth"
    source.mkdir()
    data = {}
    for part, ids in (("train", np.arange(20)), ("validation", np.arange(20, 30))):
        data[part + "_ids"] = ids
        data[part + "_y"] = ids % 10
        data[part + "_X"] = np.column_stack((ids % 10, ids))
    np.savez(source / "data.npz", **data)
    plan = dict(start=20, milestones=[30], seeds=[8, 3], backend=pilot.backend(), numpy=np.__version__,
                data_sha256=pilot.sha(source / "data.npz"), sources={})
    atomic_json(source / "plan.json", plan)
    misses = {"fixed100": 6, "fixed200": 3, "fixed400": 1, "guided": 2, "random": 4}

    def restore(root, config, digest, seed, arm, completed):
        assert root == output and config == plan and digest == pilot.sha(source / "plan.json")
        assert seed in plan["seeds"] and completed == 30
        (root / arm / f"seed_{seed}").mkdir(parents=True, exist_ok=True)
        n = growth.FIXED.get(arm, 200)
        net = ReferenceNetwork(PowerLawConfig(n_input=2, incoming_sum=1., n_exc=n), seed=seed)
        net.theta[0] = misses[arm] + int(seed == 3)
        net.last_post[:11] = 1.
        events = [] if arm in growth.FIXED else [dict(position=20, added=100, theta=20.)]
        pairs = 30*n if not events else 4000
        return net, dict(completed=completed, seed=seed, arm=arm, attempts=31, pair_examples=pairs,
                         pair_attempts=pairs+n, exc=90, inh=70, events=events)

    def responses(net, images, ids, *, seed):
        assert seed in (100008, 100003)
        digit = images[:, 0].copy()
        digit += (ids >= 20) & (digit < net.theta[0])
        spikes = np.eye(net.config.n_exc, dtype=int)[digit] * 5
        return spikes, np.zeros_like(spikes, float), 1 + (ids % 10 == 0)

    monkeypatch.setattr(growth, "restore", restore)
    monkeypatch.setattr(fast, "_fingerprint", lambda: {"backend": "test"})
    monkeypatch.setattr(fast.lif_frozen, "frozen_responses", responses)
    monkeypatch.setattr(fast, "frozen_responses", responses)
    return source, output


def test_score_replays_its_own_cache_and_rejects_changes(study, monkeypatch):
    folder = study[1] / "guided" / "seed_8"
    row = report.score(*study, "guided", 8)
    assert row == pilot.read(folder / "score.json")
    assert row["results"]["budgets"]["20"]["accuracy"] == .8
    metric = row["metrics"]
    assert metric["active"] == 11 and metric["unassigned"] == 190
    assert metric["input_synapses"] == 400 and metric["validation_attempts"] == 11
    assert metric["pair_attempts"] == 4200 and metric["mean_capacity"] == 4000/30
    monkeypatch.setattr(report, "_fill_cache", lambda *a: pytest.fail("Repeated frozen inference"))
    assert report.score(*study, "guided", 8) == row
    row["metrics"]["active"] += 1
    atomic_json(folder / "score.json", row)
    with pytest.raises(ValueError, match="Stored score"):
        report.score(*study, "guided", 8)
    (folder / "responses.npz").unlink()
    with pytest.raises(ValueError, match="spike cache"):
        report.score(*study, "guided", 8)


def test_paired_summary_requires_all_models_and_reconstructs_predictions(study, monkeypatch):
    hits = {}
    for arm in growth.ARMS:
        rows = [report.score(*study, arm, seed) for seed in (8, 3)]
        pred = [r["results"]["budgets"]["20"]["predictions"] for r in rows]
        hits[arm] = (np.asarray(pred) == np.arange(10)).astype(int)
    monkeypatch.setattr(report, "_fill_cache", lambda *a: pytest.fail("Summary must use saved spikes"))
    summary = report.summarize(*study)
    assert summary == pilot.read(study[1] / "summary.json") == report.summarize(*study)
    assert summary["seeds"] == [8, 3]
    assert summary["arms"]["guided"]["per_seed"] == [.8, .7]
    assert summary["arms"]["guided"]["mean_accuracy"] == .75
    assert summary["arms"]["fixed400"]["means"]["capacity"] == 400
    assert summary["guided_minus"] == {arm: paired_effect(hits["guided"] - correct, np.arange(10))
                                       for arm, correct in hits.items() if arm != "guided"}
    assert summary["fixed200_minus_fixed400"] == paired_effect(hits["fixed200"] - hits["fixed400"], np.arange(10))
    (study[1] / "random" / "seed_3" / "score.json").unlink()
    with pytest.raises(ValueError, match="Missing score"):
        report.summarize(*study)


@pytest.mark.parametrize("arm,seed", [("historical", 3), ("fixed100", 42)])
def test_unplanned_model(study, arm, seed):
    with pytest.raises(ValueError, match="Unplanned"):
        report.score(*study, arm, seed)


def test_recruited_spikes_are_masked_only_in_the_readout(tmp_path):
    path = tmp_path / "responses.npz"
    # First ten cells respond to their own digit. The extra pair fires on
    # digit 0 and never participates in the original cells' calibration.
    train = np.column_stack((np.eye(10), np.eye(10)[:, 0], np.zeros(10)))
    valid = train.copy()
    valid[0, 0] = 0
    np.savez(path, readout_y=np.arange(10), validation_y=np.arange(10),
             readout_spikes=train, validation_spikes=valid)
    assert report._recruited_activity(path, 10) == dict(
        original_votes_accuracy=.9, recruited_spike_fraction=.1, recruited_responsive=1)
    assert report._recruited_activity(path, 12) == dict(
        original_votes_accuracy=1., recruited_spike_fraction=0., recruited_responsive=0)
