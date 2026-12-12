"""Replay recruitment controls with a tiny, label-free synthetic pilot."""

import numpy as np
import pytest

from examples import lif_control_patterns, lif_recruitment
from examples import mnist_growth as growth
from examples import mnist_growth_controls as controls
from examples import mnist_power_curve as curve
from examples import mnist_power_law as law
from examples.training_checkpoint import atomic_json, directory_digest
from tests.test_mnist_growth import source


@pytest.fixture
def pilot(source, tmp_path, monkeypatch, request):
    # Two birth windows. The larger fixture reaches exactly 134 pairs.
    n = 3 * getattr(request, "param", 1)
    images = np.random.default_rng(42).integers(50, 256, (2*n + 2, 8))
    np.savez_compressed(source / "data.npz", train_X=images[:n], extra_X=images[n:],
                        train_ids=np.arange(n), extra_ids=np.arange(n, len(images)), validation_ids=[len(images)])
    plan = law.read(source / "plan.json")
    plan.update(start=n, milestones=[2*n, len(images)], data_sha256=law.sha(source / "data.npz"))
    atomic_json(source / "plan.json", plan)
    root = tmp_path / "pilot"
    growth.train(source, root, 3, "fixed100", stop_after=n)
    with monkeypatch.context() as patch:
        # Prescribe one birth per three observations only in the pilot.
        patch.setattr(lif_recruitment.Window, "observe",
                      lambda self, tape, exc, weights: self.candidates.append(np.ones(tape.shape[1])))
        patch.setattr(lif_recruitment.Window, "select", lambda self, limit: self.candidates[::3][:limit])
        growth.train(source, root, 3, "guided")
    return root


@pytest.mark.parametrize("arm", ["single", "groups", "pixels"])
def test_controls_share_birth_schedule_and_resume_exactly(tmp_path, source, pilot, arm, monkeypatch):
    plan, rows, digest = curve.load_plan(source)
    guided, schedule = growth.restore(pilot, plan, digest, 3, "guided", 8)
    before = directory_digest(pilot)
    full, split = tmp_path / "full", tmp_path / "split"
    expected, stats = controls.train(source, pilot, full, 3, arm)
    with monkeypatch.context() as patch:
        patch.setattr(growth, "present", lambda *a, **k: pytest.fail("Replayed shared training prefix"))
        first, cursor = controls.train(source, pilot, split, 3, arm, stop_after=3)
    prefix, base = growth.restore(pilot, plan, digest, 3, "fixed100", 3)
    born, _ = growth.restore(pilot, plan, digest, 3, "guided", 3)
    assert first.config.n_exc == 101 and first.step_count == prefix.step_count
    for key in ("attempts", "pair_examples", "pair_attempts", "exc", "inh"):
        assert cursor[key] == base[key]
    np.testing.assert_array_equal(first.weights[:, :100], prefix.weights)
    np.testing.assert_array_equal(first.theta, born.theta)
    np.testing.assert_array_equal(first.delays, born.delays)
    images = rows["train_X"][np.random.default_rng(3).permutation(3)]
    patterns, selection = lif_control_patterns.patterns(arm, images, 3, 0, schedule["events"][0], prefix.config)
    bank = growth.initial(growth.PowerLawConfig(power_eta=plan["eta"]), 3, 400)
    imprint = lif_recruitment.Window.imprint(bank.weights[:, 100:101], patterns, prefix.config.weight_max)
    np.testing.assert_array_equal(first.weights[:, 100:], imprint)
    assert cursor["selection"] == [selection]
    actual, progress = controls.train(source, pilot, split, 3, arm, resume=True)
    assert progress == stats and actual.state_digest() == expected.state_digest()
    assert progress["guided_state"] == guided.state_digest()
    assert progress["events"] == schedule["events"] and len(progress["selection"]) == 2
    assert progress["pair_examples"] == schedule["pair_examples"]
    assert actual.config.n_exc == progress["target"] == 102
    assert directory_digest(pilot) == before


@pytest.mark.parametrize("arm,width", [("fixed134", 134), ("matched", 102)])
def test_fixed_controls_train_at_full_width_from_first_image(tmp_path, source, pilot, arm, width):
    output = tmp_path / "fixed"
    plan, rows, _ = curve.load_plan(source)
    expected = growth.initial(growth.PowerLawConfig(power_eta=plan["eta"]), 3, width)
    first = rows["train_X"][np.random.default_rng(3).permutation(3)]
    extra = rows["extra_X"][np.random.default_rng([3, 3]).permutation(5)]
    for pos, image in enumerate(np.vstack((first, extra))):
        law.present({"power_law": expected}, image, 3, pos, False)
    controls.train(source, pilot, output, 3, arm, stop_after=6)
    model, stats = controls.train(source, pilot, output, 3, arm, resume=True)
    assert model.state_digest() == expected.state_digest()
    assert stats["events"] == [] and stats["target"] == width
    assert stats["pair_examples"] == width * 8 and stats["pair_attempts"] == width * stats["attempts"]


@pytest.mark.parametrize("pilot", [17], indirect=True)
def test_matched_can_reuse_trained_fixed134(tmp_path, source, pilot, monkeypatch):
    output = tmp_path / "fixed"
    expected, _ = controls.train(source, pilot, output, 3, "fixed134")
    monkeypatch.setattr(growth, "present", lambda *a, **k: pytest.fail("Repeated fixed-width training"))
    actual, stats = controls.train(source, pilot, output, 3, "matched")
    assert stats["arm"] == "matched" and stats["target"] == 134
    assert actual.state_digest() == expected.state_digest()
    plan, _, digest = curve.load_plan(source)
    restored, record = controls.restore(output, plan, digest, 3, "matched", 104)
    assert record == stats and restored.state_digest() == expected.state_digest()


def test_rejects_mismatched_study_or_changed_birth_schedule(tmp_path, source, pilot):
    output = tmp_path / "controls"
    plan, _, _ = curve.load_plan(source)
    for seed, arm, stop in ((2, "single", 3), (3, "guided", 3), (3, "single", 4)):
        with pytest.raises(ValueError, match="Unplanned"):
            controls.train(source, pilot, output, seed, arm, stop_after=stop)
    controls.train(source, pilot, output, 3, "single", stop_after=3)
    with pytest.raises(FileExistsError, match="resume"):
        controls.train(source, pilot, output, 3, "single")
    with pytest.raises(ValueError, match="protocol"):
        controls.restore(output, plan, "different", 3, "single", 3)
    path = curve.sample_path(pilot / "guided", 3, 8) / "metadata.json"
    changed = law.read(path)
    event = changed["metadata"]["events"][0]
    event["theta"] += 1
    atomic_json(path, changed)
    with pytest.raises(ValueError, match="pilot mismatch"):
        controls.train(source, pilot, output, 3, "single", resume=True)
    event["position"] += 1
    atomic_json(path, changed)
    with pytest.raises(ValueError, match="pilot schedule"):
        controls.train(source, pilot, output, 3, "groups")
