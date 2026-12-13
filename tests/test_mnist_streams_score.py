"""Paired effects and frozen stream identity in the MNIST order study."""

import json

import numpy as np
import pytest

from examples import mnist_streams_score as scoring
from examples import mnist_temporal as readout


def predictions(n):
    truth = np.arange(10)
    guess = np.where(truth < n, truth, (truth+1) % 10)
    return dict(purity=(truth+1) % 10, count=guess, logistic=truth, halves=guess, shuffled=guess)


def test_factorial_pairs_networks_and_images_before_averaging():
    truth = np.arange(10)
    sizes = dict(original=[5, 6, 8], order=[7, 7, 8], spikes=[4, 5, 8], both=[8, 7, 7])
    groups = {k: readout.summarize([predictions(n) for n in values], truth)
              for k, values in sizes.items()}
    effects = scoring.factorial(groups, truth)
    # First network: order changes 50% to 70% with old draws, 40% to 80% with new draws.
    assert effects["order"]["seed_gains_pp"] == pytest.approx([30, 15, -5])
    assert effects["spikes"]["seed_gains_pp"] == pytest.approx([0, -5, -5])
    assert effects["interaction"]["seed_gains_pp"] == pytest.approx([20, 10, -10])
    assert effects["order"]["mean_gain_pp"] == pytest.approx(40/3)
    groups["order"]["count"]["correct"].reverse()
    with pytest.raises(ValueError, match="paired"):
        scoring.factorial(groups, truth)


def test_group_uses_fixed_evaluation_streams_and_requires_all_networks(monkeypatch, tmp_path):
    truth = np.arange(10)
    plan = dict(timing="halves")
    data = dict(train_y=truth.copy(), validation_y=truth)
    seeds = [304, 305, 306]
    old = dict(models={"200": readout.summarize([predictions(6)] * 3, truth)},
               runs={"200": [dict(initial=s) for s in seeds]})
    args = (tmp_path, plan, data, "plan", old, "order", 200, 2)
    with pytest.raises(ValueError, match="Incomplete"):
        scoring.group(*args, False)
    for seed in seeds:
        scoring.base.path(tmp_path / "order", 200, seed, scoring.base.END).mkdir(parents=True)
    observed = []

    def record(root, lock, arrays, digest, width, seed, verify):
        assert digest == scoring.study.arm_digest("plan", "order")
        assert root == tmp_path / "order"
        return dict(train=seed, validation=seed), dict(train=None, validation=None), dict(initial=seed)

    def decode(train, labels, validation, width, stream, chosen):
        assert labels is data["train_y"] and chosen == "halves"
        observed.append((train, validation, width, stream))
        return predictions(8)

    monkeypatch.setattr(scoring.previous, "record", record)
    monkeypatch.setattr(readout, "predictions", decode)
    monkeypatch.setattr(readout, "missing_support", lambda *args: {})
    with pytest.raises(FileNotFoundError):
        scoring.group(*args, True)
    record1 = scoring.group(*args, False)
    assert observed == [(s, s, 200, s-3) for s in seeds]
    assert record1["comparison"]["new_minus_original"]["count"]["mean_gain_pp"] == pytest.approx(20)
    assert scoring.group(*args, True) == record1
    old["runs"]["200"][0]["initial"] = 303
    with pytest.raises(ValueError, match="initial"):
        scoring.group(*args, True)


def test_run_binds_data_and_rejects_an_unmatched_control(tmp_path, monkeypatch):
    for opts in (dict(arm="both"), dict(width=200), dict(arm="original", width=400)):
        with pytest.raises(ValueError, match="matched"):
            scoring.run(tmp_path, tmp_path, **opts)
    for name in ("plan.json", "summary.json", "data.npz"):
        (tmp_path / name).write_text(json.dumps({"models": {"400": {}}}))
    digest = scoring.pilot.sha(tmp_path / "summary.json")
    plan = dict(parent_summary=digest, parent_sha256=digest, data_sha256=digest,
                seeds=list(scoring.base.STREAMS), keys=scoring.study.keys(),
                timing="halves", smoothing=.1)
    monkeypatch.setattr(scoring.study, "load", lambda _: (plan, {}, "digest"))
    with pytest.raises(ValueError, match="Incomplete"):
        scoring.run(tmp_path, tmp_path / "output")
    (tmp_path / "data.npz").write_bytes(b"other")
    with pytest.raises(ValueError, match="baseline"):
        scoring.run(tmp_path, tmp_path / "output")
