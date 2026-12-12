"""Integration checks for paired training, checkpoint recovery and score replay."""

from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from examples import mnist_power_law as pilot
from examples import mnist_power_normalization as normalization
from examples import mnist_power_rate as rate
from examples import mnist_power_validation as validation
from examples.mnist_paper_reference import PowerLawConfig


def tiny_config():
    return PowerLawConfig(n_input=4, n_exc=3, incoming_sum=1., threshold_e=-120.,
                          presentation_ms=2., rest_ms=1., min_spikes=1,
                          refractory_e=.5, integration_substeps=2)


def test_matched_retries_and_learning_when_power_is_not_normalized(monkeypatch):
    cfg = tiny_config()
    nets = pilot.models(cfg, 7)
    for model in nets.values():
        np.testing.assert_array_equal(model.weights, nets['no_stdp'].weights)
        np.testing.assert_array_equal(model.delays, nets['no_stdp'].delays)
    calls = {k: [] for k in pilot.ARMS}
    normalized = []
    for arm, model in nets.items():
        def fake(tape, *, learn, adapt, name=arm):
            calls[name].append((tape, learn, adapt))
            enough = name != 'power_law' or len(calls[name]) == 2
            return np.array([int(enough)]), np.array([1]), None
        monkeypatch.setattr(model, 'advance', fake)
        monkeypatch.setattr(model, 'normalize', lambda name=arm: normalized.append(name))
        monkeypatch.setattr(model, 'rest', lambda **kw: None)
    tries, _ = pilot.present(nets, np.ones(4), 7, 0, False)
    assert tries == 2 and normalized == ['triplet', 'triplet']
    for arm, history in calls.items():
        assert len(history) == 2
        for i, (tape, learn, adapt) in enumerate(history):
            assert tape is calls['power_law'][i][0]
            assert learn == (arm != 'no_stdp') and adapt


@pytest.mark.parametrize('normalize', [False, True])
def test_interrupt_and_resume_across_epochs(tmp_path, normalize):
    cfg = tiny_config()
    plan = dict(epochs=2, checkpoint_every=3, config=asdict(cfg), normalize_power=normalize)
    images = np.random.default_rng(42).integers(50, 255, (5,4))
    full, stats = pilot.train(tmp_path/'full', plan, 'plan', 7, images)
    root = tmp_path/'resume'
    pilot.train(root, plan, 'plan', 7, images, stop_after=4)
    with pytest.raises(ValueError, match='study mismatch'):
        pilot.train(root, plan, 'different', 7, images, resume=True)
    resumed, progress = pilot.train(root, plan, 'plan', 7, images, resume=True)
    assert progress == stats and stats['completed'] == 10
    initial = pilot.models(cfg, 7)
    for arm in pilot.ARMS:
        assert full[arm].state_digest() == resumed[arm].state_digest()
        assert full[arm].step_count == stats['attempts'] * 6
        assert np.any(full[arm].theta != initial[arm].theta)
    np.testing.assert_array_equal(initial['no_stdp'].weights, full['no_stdp'].weights)
    assert np.any(initial['power_law'].weights != full['power_law'].weights)
    assert np.any(initial['triplet'].weights != full['triplet'].weights)


@pytest.fixture
def tiny_study(tmp_path, monkeypatch):
    raw = SimpleNamespace(data=np.random.default_rng(42).integers(0,256,(60010,4)),
                          target=np.arange(60010) % 10)
    # A test label that cannot be converted to an integer must never be read.
    raw.target = raw.target.astype(object)
    raw.target[60000:] = None
    monkeypatch.setattr(pilot, 'fetch_openml', lambda *args, **kwargs: raw)
    out = tmp_path/'study'
    pilot.make_plan(out, tiny_config(), [3], 2, 1, [1,2], 42, 1, 10, False)
    _, data, _ = pilot.load_plan(out, training=True)
    return raw, out, data


def test_canonical_rows_and_full_replay(tmp_path, monkeypatch, tiny_study):
    raw, out, data = tiny_study
    assert not set(data['train_ids']) & set(data['validation_ids'])
    assert max(data['validation_ids']) < 60000 and max(data['train_ids']) < 60000
    np.testing.assert_array_equal(data['train_X'], raw.data[data['train_ids']])
    np.testing.assert_array_equal(np.bincount(data['train_y']), np.full(10,2))
    with pytest.raises(ValueError, match="Unplanned"):
        pilot.run(out, 5, False)
    pilot.run(out, 3, False)
    pilot.summarize(out)
    report = pilot.read(out/'summary.json')
    assert report['complete'] and set(report['budgets']) == {'10','20'}
    assert set(report['budgets']['20']['power_minus']) == {'triplet','no_stdp'}
    paired = tmp_path / 'normalized'
    normalization.run(out, paired, 3)
    normalization.summarize(out, paired)
    comparison = pilot.read(paired / 'summary.json')
    for k in ('10', '20'):
        scores = comparison['budgets'][k]['mean_accuracy']
        assert all(scores[a] == report['budgets'][k]['mean_accuracy'][a] for a in pilot.ARMS)
        assert 'normalized' in scores
    with pytest.raises(FileExistsError):
        normalization.run(out, paired, 3)
    with pytest.raises(FileExistsError):
        pilot.run(out, 3, True)
    cache = out/'seed_3'/'power_law.npz'
    cache.write_bytes(cache.read_bytes() + b'x')
    with pytest.raises(ValueError, match="Response file changed"):
        pilot.summarize(out)
    monkeypatch.setattr(pilot, "backend", lambda: {"name": "other"})
    with pytest.raises(ValueError, match="backend"):
        pilot.load_plan(out, training=True)
    (out/'data.npz').write_bytes(b'changed')
    with pytest.raises(ValueError, match='image data'):
        pilot.load_plan(out, training=False)


def test_rate_screen_and_matched_replay(tmp_path, tiny_study):
    _, out, data = tiny_study
    paired = tmp_path/'normalized'
    pilot.run(out, 3, False)
    normalization.run(out, paired, 3)
    screen = rate.run(out, paired, None, 3, screen_only=True)
    assert screen["presentations"] == 10 and screen["selected"] == .002
    attempts = pilot.read(paired/'seed_3'/'summary.json')['metadata']['attempts']
    original = pilot.read(out/'seed_3'/'summary.json')['results']['power_law']
    replayed = rate.replay(tiny_config(), data['train_X'], 3, attempts)
    assert replayed.state_digest() == original['state_sha256']
    with pytest.raises(ValueError, match="retry"):
        rate.replay(tiny_config(), data['train_X'], 3, [0])
    lower = rate.run(out, paired, tmp_path/'lower', 3, eta=.001)
    assert set(lower['results']['budgets']) == {'10', '20'}
    trained = rate.ReferenceNetwork.load(tmp_path/'lower'/'seed_3'/'checkpoint', lower['metadata'])
    assert trained.config == replace(tiny_config(), power_eta=.001)


def test_frozen_validation_excludes_all_pilot_rows(tmp_path, tiny_study):
    raw, out, data = tiny_study
    pilot.run(out, 3, False)
    normalization.run(out, tmp_path/'normalized', 3)
    rate.run(out, tmp_path/'normalized', tmp_path/'lower', 3, eta=.001)
    heldout = tmp_path/'heldout'
    fresh = validation.run(out, tmp_path/'lower', heldout, per_class=2, workers=2)
    with np.load(heldout/'cohort.npz') as rows:
        assert not set(rows['ids']) & set(np.r_[data['train_ids'], data['validation_ids']])
        assert np.all(rows['ids'] < 60000)
        np.testing.assert_array_equal(np.bincount(rows['labels']), np.full(10, 2))
        with np.load(heldout/'3-lower_rate.npz') as scored:
            assert fresh['mean_accuracy']['lower_rate'] == np.mean(scored['predictions'] == rows['labels'])
    raw.data[data['train_ids'][0], 0] += 1
    with pytest.raises(ValueError, match="original split"):
        validation.cohort(raw, data, 2, 42)
    raw.data[data['train_ids'][0], 0] -= 1
    cache = tmp_path/'lower'/'seed_3'/'responses.npz'
    cache.write_bytes(cache.read_bytes() + b'x')
    with pytest.raises(ValueError, match='Calibration cache'):
        validation.run(out, tmp_path/'lower', tmp_path/'invalid', per_class=2)


@pytest.mark.parametrize("seeds,budgets", [([1,1],[1]), ([1],[1,1]), ([1],[3]), ([-1],[1])])
def test_plan_rejects_bad_seeds_or_label_budgets_before_data_access(tmp_path, seeds, budgets):
    with pytest.raises(ValueError, match='label budgets'):
        pilot.make_plan(tmp_path/'study', tiny_config(), seeds, 2, 1, budgets, 42, 1, 1, False)


def test_retry_limit_is_enforced_for_silent_training():
    c = replace(tiny_config(), threshold_e=1000., max_attempts=2)
    nets = pilot.models(c, 7)
    with pytest.raises(RuntimeError, match="retry budget"):
        pilot.present(nets, np.ones(4), 7, 0, False)
    assert all(n.step_count == 12 for n in nets.values())


def test_normalized_variant_reuses_every_attempt_across_epochs(tmp_path):
    cfg = tiny_config()
    images = np.random.default_rng(42).integers(50, 255, (5,4))
    plan = dict(epochs=2, checkpoint_every=10, config=asdict(cfg), normalize_power=False)
    nets, progress = pilot.train(tmp_path/'baseline', plan, 'plan', 7, images)
    original, normalized, attempts = normalization.replay(cfg, images, 7, 2)
    assert sum(attempts) == progress['attempts'] and len(attempts) == 10
    assert original.state_digest() == nets['power_law'].state_digest()
    assert normalized.step_count == original.step_count
    np.testing.assert_array_equal(normalized.delays, original.delays)
    assert np.any(normalized.weights != original.weights)
