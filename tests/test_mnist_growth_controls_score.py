"""Reconstruct scores for recruitment controls from paired synthetic spike trains."""

from dataclasses import replace

import numpy as np
import pytest

from examples import lif_control_patterns, lif_recruitment, mnist_power_fast as fast
from examples import mnist_growth as growth, mnist_growth_controls as controls
from examples import mnist_growth_controls_score as report, mnist_growth_score as original
from examples import mnist_power_law as law
from examples.mnist_paper_reference import ReferenceNetwork
from examples.mnist_replication_summary import paired_effect
from examples.training_checkpoint import atomic_json, directory_digest
from tests.test_mnist_growth import source
from tests.test_mnist_growth_score import study


@pytest.fixture
def trial(study, tmp_path, monkeypatch):
    source, pilot = study
    output = tmp_path / "controls"
    for arm in ("guided", "random"):
        for seed in (8, 3):
            original.score(source, pilot, arm, seed)

    def restore(root, plan, digest, seed, arm, end):
        assert root == output
        model, progress = growth.restore(pilot, plan, digest, seed, "guided", end)
        progress.update(arm=arm, guided_state=model.state_digest(), selection=[dict(positions=[1, 0])])
        if arm in controls.FIXED:
            width = 134 if arm == "fixed134" else model.config.n_exc
            model = ReferenceNetwork(replace(model.config, n_exc=width), seed=seed)
            progress.update(events=[], selection=[], pair_examples=end*width, pair_attempts=progress["attempts"]*width)
        # The synthetic responder uses theta[0] to determine the number of misses.
        model.theta[0] = {"single": 5, "groups": 1, "pixels": 3, "fixed134": 4, "matched": 3}[arm]
        (output / arm / f"seed_{seed}").mkdir(parents=True, exist_ok=True)
        return model, progress

    monkeypatch.setattr(controls, "restore", restore)
    return source, pilot, output


def test_complete_control_summary_replays_spikes_and_preserves_pilot(trial, monkeypatch):
    source, pilot, output = trial
    for seed in (8, 3):
        original.score(source, pilot, "fixed100", seed)
    before = directory_digest(pilot)
    for arm in controls.ARMS:
        for seed in (8, 3):
            row = report.score(*trial, arm, seed)
            assert row == law.read(output / arm / f"seed_{seed}" / "score.json")
            assert ("recruited_responsive" in row["metrics"]) == (arm not in controls.FIXED)
    monkeypatch.setattr(original, "_fill_cache", lambda *a: pytest.fail("Repeated frozen inference"))
    result = report.summarize(*trial)
    assert result == law.read(output / "summary.json") == report.summarize(*trial)
    assert result["seeds"] == [8, 3] and result["calibration"] == 20
    assert set(result["arms"]) == {"guided", "random", "fixed100", *controls.ARMS}
    assert result["arms"]["guided"]["per_seed"] == [.8, .7]
    assert result["arms"]["matched"]["means"]["capacity"] == 200
    assert result["arms"]["fixed134"]["metrics"]["capacity"] == [134, 134]
    hits = {}
    for arm in result["arms"]:
        root = output if arm in controls.ARMS else pilot
        rows = [law.read(root / arm / f"seed_{s}" / "score.json") for s in result["seeds"]]
        pred = np.asarray([r["results"]["budgets"]["20"]["predictions"] for r in rows])
        hits[arm] = (pred == np.arange(10)).astype(int)
    assert result["guided_minus"] == {arm: paired_effect(hits["guided"] - h, np.arange(10))
                                      for arm, h in hits.items() if arm != "guided"}
    assert result["minus_random_weights"] == {
        arm: paired_effect(hits[arm] - hits["random"], np.arange(10))
        for arm in ("single", "pixels", "groups")}
    assert result["primary"] == report._decision(result["guided_minus"]["groups"])
    for a, b in (("groups", "pixels"), ("pixels", "single")):
        assert result[f"{a}_minus_{b}"] == paired_effect(hits[a] - hits[b], np.arange(10))
    assert directory_digest(pilot) == before
    (output / "pixels" / "seed_3" / "score.json").unlink()
    with pytest.raises(ValueError, match="Missing score"):
        report.summarize(*trial)


@pytest.mark.parametrize("change", [dict(events=[]), dict(guided_state="other"), dict(pair_examples=999)])
def test_mismatched_training_is_rejected_before_freezing(trial, monkeypatch, change):
    restore = controls.restore

    def changed(*args):
        net, progress = restore(*args)
        return net, dict(progress, **change)

    monkeypatch.setattr(controls, "restore", changed)
    with pytest.raises(ValueError, match="guided model"):
        report.score(*trial, "single", 8)
    assert not list(trial[2].rglob("responses.npz"))


@pytest.mark.parametrize("arm", ["guided", "single"])
def test_changed_cache_is_not_replaced(trial, arm):
    report.score(*trial, "single", 8)
    root = trial[1] if arm == "guided" else trial[2]
    path = root / arm / "seed_8" / "responses.npz"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="spike cache"):
        report.score(*trial, "single", 8)
    assert path.read_bytes() == b"changed"


def test_summary_checks_uniform_draws_and_identical_width_controls(source, tmp_path, monkeypatch):
    pilot, output = tmp_path / "pilot", tmp_path / "controls"
    images = np.random.default_rng(42).integers(50, 256, (52, 8))
    np.savez(source / "data.npz", train_X=images[:20], extra_X=images[20:42], validation_X=images[42:],
             train_ids=np.arange(20), extra_ids=np.arange(20, 42), validation_ids=np.arange(42, 52),
             train_y=np.arange(20) % 10, validation_y=np.arange(10))
    plan = law.read(source / "plan.json")
    plan.update(start=20, milestones=[40, 42], data_sha256=law.sha(source / "data.npz"))
    atomic_json(source / "plan.json", plan)
    monkeypatch.setattr(fast, "_fingerprint", lambda: {"backend": "test"})
    monkeypatch.setattr(fast.lif_frozen, "frozen_responses", fast.frozen_responses)
    # Force two births of 17 pairs, then replay each intervention via its real checkpoints.
    with monkeypatch.context() as patch:
        patch.setattr(lif_recruitment.Window, "observe",
                      lambda self, tape, exc, weights: self.candidates.append(np.ones(tape.shape[1])))
        patch.setattr(lif_recruitment.Window, "select", lambda self, limit: self.candidates[:17])
        for arm in ("fixed100", "guided", "random"):
            growth.train(source, pilot, 3, arm)
            original.score(source, pilot, arm, 3)
    monkeypatch.setattr(lif_control_patterns, "poisson_tape", lambda image, config, seed: image[None])
    rows = {}
    for arm in controls.ARMS:
        controls.train(source, pilot, output, 3, arm)
        rows[arm] = report.score(source, pilot, output, arm, 3)
    assert report.summarize(source, pilot, output)["arms"]["matched"]["metrics"]["capacity"] == [134]

    # Inject disagreements only after individual score verification.
    monkeypatch.setattr(report, "_score", lambda root, plan, data, digest, arm, *a, **k: rows[arm])
    rows["pixels"]["progress"]["selection"][1]["positions"].reverse()
    with pytest.raises(ValueError, match="different positions"):
        report.summarize(source, pilot, output)
    rows["pixels"]["progress"]["selection"][1]["positions"].reverse()
    rows["matched"]["state"] = "different"
    with pytest.raises(ValueError, match="fixed controls disagree"):
        report.summarize(source, pilot, output)
    rows["matched"]["state"] = rows["fixed134"]["state"]
    rows["matched"]["results"]["budgets"]["20"]["predictions"][0] += 1
    with pytest.raises(ValueError, match="fixed controls disagree"):
        report.summarize(source, pilot, output)


@pytest.mark.parametrize("gain,consistent,lower,passed", [
    (1., True, .01, True), (.99, True, .1, False), (1.2, False, .1, False), (2., True, 0., False),
])
def test_primary_decision_requires_size_consistency_and_positive_interval(gain, consistent, lower, passed):
    effect = dict(mean_gain_pp=gain, positive_each_seed=consistent,
                  conditional_image_bootstrap_95_pp=[lower, 3.])
    assert report._decision(effect) == dict(contrast="guided_minus_groups", minimum_gain_pp=1., passed=passed)
