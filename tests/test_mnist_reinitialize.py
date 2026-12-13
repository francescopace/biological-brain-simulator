"""Verify that new weights and delays retain the original MNIST input streams."""

from functools import partial

import numpy as np
import pytest

from examples import mnist_reinitialize as replica
from examples.mnist_paper_reference import PowerLawConfig, ReferenceNetwork, poisson_tape
from examples.training_checkpoint import atomic_json


@pytest.mark.parametrize("seed, stream", [(304, 301), (305, 302), (306, 303)])
def test_order_matches_original_pilot_and_four_extensions(seed, stream):
    assert replica.STREAMS[seed] == stream
    order = replica.order(stream)
    np.testing.assert_array_equal(np.sort(order), np.arange(30000))
    np.testing.assert_array_equal(order[:1000], np.random.default_rng(stream).permutation(1000))
    for start, end in [(1000, 5000), (5000, 10000), (10000, 20000), (20000, 30000)]:
        expected = np.random.default_rng([stream, start]).permutation(end-start)
        np.testing.assert_array_equal(order[start:end], start + expected)


@pytest.fixture
def mini(monkeypatch):
    monkeypatch.delenv("BRAIN_NATIVE_LIF", raising=False)
    monkeypatch.setattr(replica, "BLOCKS", (2, 4, 6, 8, 10))
    monkeypatch.setattr(replica, "INTERVAL", 2)
    monkeypatch.setattr(replica, "END", 10)
    # Force a response on the first attempt so only inherited retries add work.
    monkeypatch.setattr(replica, "PowerLawConfig", partial(
        PowerLawConfig, n_input=8, incoming_sum=1., threshold_e=-120., min_spikes=1,
        presentation_ms=2., rest_ms=1., refractory_e=.5, integration_substeps=2))
    images = np.random.default_rng(42).integers(50, 256, (10, 8))
    plan = dict(eta=.001, fixed_attempts_400={"301": [1, 2]})
    return plan, dict(train_X=images[:4], extra_X=images[4:])


@pytest.mark.parametrize("width", [200, 400])
def test_resume_preserves_initial_bank_order_and_poisson_keys(tmp_path, mini, width, monkeypatch):
    plan, data = mini
    observed = []

    def trace(image, config, *, seed, attempt):
        observed.append((image.tolist(), list(seed.entropy), attempt))
        return poisson_tape(image, config, seed=seed, attempt=attempt)

    monkeypatch.setattr(replica, "poisson_tape", trace)
    monkeypatch.setattr(replica.pilot, "poisson_tape", trace)
    run = partial(replica.train_one, tmp_path, plan, data, "plan", width, 304)
    run(resume=False, stop=4)
    with pytest.raises(FileExistsError, match="resume"):
        run(resume=False, stop=10)
    run(resume=True, stop=10)
    saved, meta = replica.restore(tmp_path, plan, "plan", width, 304, 10)

    # Rebuild a continuous trajectory using the first columns of the new 400-cell bank.
    bank = ReferenceNetwork(replica.PowerLawConfig(power_eta=.001), seed=304)
    bank.normalize()
    model = ReferenceNetwork(replica.PowerLawConfig(power_eta=.001, n_exc=width))
    model.weights[:] = bank.weights[:, :width]
    model.delays[:] = bank.delays[:, :width]
    images = np.concatenate((data["train_X"], data["extra_X"]))
    expected = []
    for pos, index in enumerate(replica.order(301)):
        image = images[index]
        for attempt in range(2 if width == 400 and pos == 1 else 1):
            key = [301, 0, pos, attempt]
            expected.append((image.tolist(), key, attempt))
            tape = poisson_tape(image, model.config, seed=np.random.SeedSequence(key), attempt=attempt)
            model.advance(tape, learn=True, adapt=True)
            model.rest(learn=True, adapt=True)
    assert observed == expected
    assert meta == dict(seed=304, stream=301, width=width, plan_sha256="plan",
                        completed=10, attempts=len(expected))
    assert saved.state_digest() == model.state_digest()


def test_resume_rejects_missing_checkpoint_changed_plan_and_corruption(tmp_path, mini):
    plan, data = mini
    replica.train_one(tmp_path, plan, data, "plan", 400, 304, False, 4)
    with pytest.raises(ValueError, match="Unrelated"):
        replica.train_one(tmp_path, plan, data, "other", 400, 304, True, 6)
    replica.path(tmp_path, 400, 304, 2).rename(tmp_path / "missing")
    with pytest.raises(ValueError, match="Missing"):
        replica.train_one(tmp_path, plan, data, "plan", 400, 304, True, 6)
    with (replica.path(tmp_path, 400, 304, 4) / "arrays.npz").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        replica.restore(tmp_path, plan, "plan", 400, 304, 4)


@pytest.mark.parametrize("field, value", [("stream", 304), ("width", 200), ("attempts", 2)])
def test_restore_checks_stream_width_and_clock(tmp_path, mini, field, value):
    plan, data = mini
    replica.train_one(tmp_path, plan, data, "plan", 400, 304, False, 2)
    path = replica.path(tmp_path, 400, 304, 2) / "metadata.json"
    record = replica.pilot.read(path)
    record["metadata"][field] = value
    atomic_json(path, record)
    with pytest.raises(ValueError, match="Unrelated|clock"):
        replica.restore(tmp_path, plan, "plan", 400, 304, 2)


def test_only_complete_checkpoint_intervals_can_be_requested(tmp_path, mini):
    for stop in (0, 3, 12):
        with pytest.raises(ValueError, match="planned checkpoint"):
            replica.train(tmp_path, stop_after=stop)
