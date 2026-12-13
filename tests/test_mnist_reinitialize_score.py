"""Paired comparisons and recording integrity for the MNIST initialization study."""

import json

import numpy as np
import pytest

from examples import mnist_reinitialize as study, mnist_reinitialize_score as scoring
from examples import mnist_temporal as readout


def test_replicated_gain_is_relative_to_the_same_new_network():
    truth = np.arange(10)
    bad = (truth + 1) % 10

    def row(n):
        predictions = np.where(truth < n, truth, bad)
        return dict(purity=bad, count=predictions, logistic=truth, halves=truth, shuffled=bad)

    previous = readout.summarize([row(10)] * 3, truth)
    current = readout.summarize([row(n) for n in (6, 8, 7)], truth, "halves")
    result = scoring.compare(current, previous, truth)
    # The count gain can replicate even if the new networks score below the old ones.
    assert result["count_gain_confirmed"]
    counts = result["new_minus_original"]["count"]
    assert counts["changed_predictions"] == [4, 2, 3]
    assert counts["seed_gains_pp"] == pytest.approx([-40, -20, -30])
    assert counts["original_mean"] == 1.
    current = readout.summarize([row(n) for n in (10, 10, 0)], truth, "halves")
    assert not scoring.compare(current, previous, truth)["count_gain_confirmed"]
    previous["count"]["correct"][0] -= 1
    with pytest.raises(ValueError, match="Reference"):
        scoring.compare(current, previous, truth)


def test_scoring_preserves_old_stream_and_verifies_both_recordings(tmp_path, monkeypatch):
    width, seed = 200, 305
    plan = dict(eta=.001)
    folder = study.path(tmp_path, width, seed, study.END)
    folder.mkdir(parents=True)
    data = dict(train_ids=np.arange(3), validation_ids=np.arange(10, 13),
                train_X=np.zeros((3, 784)), validation_X=np.ones((3, 784)))
    meta = dict(stream=302, seed=seed)
    bank = scoring.growth.initial(scoring.PowerLawConfig(power_eta=plan["eta"]), seed, width)
    monkeypatch.setattr(study, "restore", lambda *args: (bank, meta))
    calls = []

    def recording(network, images, ids, *, seed):
        calls.append((seed, int(ids[0])))
        return dict(indptr=np.arange(4), cells=np.arange(3), ticks=np.arange(3), attempts=np.ones(3, int))

    def reference(network, images, ids, *, seed):
        assert seed == 100302
        return np.eye(3, width)[ids % 10], None, np.ones(len(ids), int)

    monkeypatch.setattr(scoring.cache.lif_timing, "trace", recording)
    monkeypatch.setattr(scoring.cache, "frozen_responses", reference)
    args = (tmp_path, plan, data, "digest", width, seed)
    with pytest.raises(FileNotFoundError):
        scoring.record(*args, verify=True)
    a = scoring.record(*args, verify=False)
    b = scoring.record(*args, verify=True)
    assert a[2] == b[2] and calls == [(100302, 0), (100302, 10)]
    with (folder / "validation.npz").open("ab") as altered:
        altered.write(b"changed")
    with pytest.raises(ValueError, match="Changed recording"):
        scoring.record(*args, verify=True)
    bank.delays[0, 0] += 1
    with pytest.raises(ValueError, match="initialization"):
        scoring.record(*args, verify=True)


def test_run_binds_previous_study_before_recording(tmp_path, monkeypatch):
    (tmp_path / "fresh").mkdir()
    reference = tmp_path / "fresh" / "summary.json"
    reference.write_text(json.dumps({}))
    original = tmp_path / "plan.json"
    original.write_text(json.dumps({}))
    plan = dict(original_sha256=scoring.pilot.sha(reference), original_plan=scoring.pilot.sha(original),
                timing="halves", smoothing=.1)
    monkeypatch.setattr(study, "load", lambda _: (plan, {}, "digest"))
    with pytest.raises(ValueError, match="Training is incomplete"):
        scoring.run(tmp_path, tmp_path)
    with pytest.raises(FileNotFoundError):
        scoring.run(tmp_path, tmp_path, verify=True)
    reference.write_text('{"changed": true}')
    with pytest.raises(ValueError, match="Original report"):
        scoring.run(tmp_path, tmp_path)
