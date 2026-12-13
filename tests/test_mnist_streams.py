"""Check paired image order, per-image Poisson draws and training checkpoints."""

from functools import partial

import numpy as np
import pytest

from examples import mnist_reinitialize as base, mnist_streams as study
from examples.mnist_paper_reference import PowerLawConfig, poisson_tape


@pytest.mark.parametrize("seed, original", [(304, 301), (305, 302), (306, 303)])
def test_factorial_schedule_preserves_image_identity_and_block_membership(seed, original):
    streams = study.keys()[str(seed)]
    assert streams == dict(original=original, order=original+100, spikes=original+200)
    old, new = base.order(original), base.order(original+100)
    for arm in ("original", "order", "spikes", "both"):
        images, positions, noise = study.schedule(streams, arm)
        np.testing.assert_array_equal(images, new if arm in ("order", "both") else old)
        # A given image keeps the same draw index even after it moves.
        np.testing.assert_array_equal(old[positions], images)
        assert noise == (original+200 if arm in ("spikes", "both") else original)
        for start, end in zip((0, *base.BLOCKS[:-1]), base.BLOCKS, strict=True):
            np.testing.assert_array_equal(np.sort(positions[start:end]), np.arange(start, end))
            if arm in ("order", "both"):
                assert not np.array_equal(old[start:end], images[start:end])


@pytest.fixture
def mini(monkeypatch):
    monkeypatch.delenv("BRAIN_NATIVE_LIF", raising=False)
    monkeypatch.setattr(base, "BLOCKS", (6, 8, 10, 12, 14))
    monkeypatch.setattr(base, "INTERVAL", 2)
    monkeypatch.setattr(base, "END", 14)
    # Force first-attempt success so every extra attempt comes from the fixed schedule.
    config = partial(PowerLawConfig, n_input=8, incoming_sum=1., threshold_e=-120.,
                     min_spikes=1, presentation_ms=2., rest_ms=1., refractory_e=.5,
                     integration_substeps=2)
    monkeypatch.setattr(study, "PowerLawConfig", config)
    monkeypatch.setattr(base, "PowerLawConfig", config)
    banks = {str(w): [study.initial(w, 304).state_digest()] for w in base.WIDTHS}
    plan = dict(eta=.001, seeds=[304], keys=study.keys(), arms=list(study.ARMS),
                banks=banks, fixed_attempts_400={"301": [2, 1, 3, 1, 1, 1]})
    images = np.random.default_rng(42).integers(50, 256, (14, 8))
    images[:, 0] = np.arange(14)
    return plan, dict(train_X=images[:8], extra_X=images[8:])


@pytest.mark.parametrize("width", [200, 400])
@pytest.mark.parametrize("arm", ["order", "spikes", "both"])
def test_resume_inside_pilot_matches_continuous_per_image_replay(tmp_path, monkeypatch, mini, width, arm):
    plan, data = mini
    observed = []

    def trace(image, config, *, seed, attempt):
        observed.append((int(image[0]), list(seed.entropy), attempt))
        return poisson_tape(image, config, seed=seed, attempt=attempt)

    monkeypatch.setattr(base, "poisson_tape", trace)
    monkeypatch.setattr(base.pilot, "poisson_tape", trace)
    run = partial(study.train_one, tmp_path, plan, data, "plan", arm, width, 304)
    run(resume=False, stop=2)
    with pytest.raises(FileExistsError, match="resume"):
        run(resume=False, stop=14)
    run(resume=True, stop=14)
    digest = study.arm_digest("plan", arm)
    saved, meta = base.restore(tmp_path / arm, plan, digest, width, 304, 14)

    # Reconstruct the run independently, attaching each retry count to its original image.
    images = np.concatenate([data["train_X"], data["extra_X"]])
    model = study.initial(width, 304)
    original = base.order(301).tolist()
    expected = []
    for idx in base.order(301 if arm == "spikes" else 401):
        pos = original.index(idx)
        attempts = plan["fixed_attempts_400"]["301"][pos] if width == 400 and pos < 6 else 1
        for attempt in range(attempts):
            key = [301 if arm == "order" else 501, 0, pos, attempt]
            expected.append((idx, key, attempt))
            tape = poisson_tape(images[idx], model.config, seed=np.random.SeedSequence(key), attempt=attempt)
            model.advance(tape, learn=True, adapt=True)
            model.rest(learn=True, adapt=True)
    assert observed == expected
    assert meta == dict(seed=304, stream=301, width=width, plan_sha256=digest,
                        completed=14, attempts=17 if width == 400 else 14)
    assert saved.state_digest() == model.state_digest()


def test_training_rejects_changed_bank_and_checkpoints_from_another_arm(tmp_path, mini):
    plan, data = mini
    run = partial(study.train_one, tmp_path, plan, data, "plan", width=400, seed=304)
    run(arm="order", resume=False, stop=4)
    (tmp_path / "order").rename(tmp_path / "both")
    with pytest.raises(ValueError, match="Unrelated"):
        run(arm="both", resume=True, stop=6)
    base.path(tmp_path / "both", 400, 304, 2).rename(tmp_path / "missing")
    with pytest.raises(ValueError, match="Missing"):
        run(arm="both", resume=True, stop=6)
    plan["banks"]["400"][0] = study.initial(400, 305).state_digest()
    with pytest.raises(ValueError, match="Initialization"):
        run(arm="spikes", resume=False, stop=2)


def test_only_planned_arms_and_streams_are_accepted(tmp_path, mini, monkeypatch):
    plan, data = mini
    with pytest.raises(ValueError, match="arm"):
        study.schedule(plan["keys"]["304"], "other")
    with pytest.raises(ValueError, match="arm"):
        study.arm_digest("plan", "original")
    monkeypatch.setattr(base, "load", lambda _: (plan, data, "digest"))
    plan["keys"]["304"]["spikes"] = 301
    with pytest.raises(ValueError, match="conditions"):
        study.load(tmp_path)
