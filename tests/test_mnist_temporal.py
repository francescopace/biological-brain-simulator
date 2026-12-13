"""Trace parity, time controls and the fresh-validation gate on small arrays."""

import json

import numpy as np
import pytest

from examples import lif_frozen, lif_timing
from examples import mnist_paper_reference as ref
from examples import mnist_temporal as readout, mnist_temporal_study as study
from examples import mnist_timing_cache as cache


def events():
    return dict(indptr=np.array([0, 4, 6]), cells=np.array([2, 0, 1, 0, 1, 0]),
                ticks=np.array([0, 0, 1000, 2800, 2700, 5599]), attempts=np.array([1, 2]))


def test_deadlines_include_spikes_on_both_sides_of_window_and_retry():
    # 8 refractory ticks. The presentation starts at 80, so an 88 is stale.
    deadlines = np.array([[88, 96, 89], [97, 96, 101]])
    cells, ticks = lif_timing.unpack_deadlines(deadlines, 2, 4, 8, start=40)
    assert ticks.tolist() == [0, 7, 8, 12]
    assert cells.tolist() == [2, 1, 0, 2]
    with pytest.raises(ValueError, match="Future"):
        lif_timing.unpack_deadlines(np.array([[97]]), 2, 4, 8, start=40)


@pytest.mark.parametrize("sub", [1, 8])
def test_substep_timestamps_against_python_spike_callbacks(sub):
    if not lif_frozen.library_path().is_file():
        pytest.skip("Optional frozen kernel")
    class Recording(ref.ReferenceNetwork):
        def power_post(self, fired, now, *, learn):
            self.record.extend((int(j), now) for j in np.flatnonzero(fired))
            super().power_post(fired, now, learn=learn)

    config = ref.PowerLawConfig(n_input=28, n_exc=5, incoming_sum=14., presentation_ms=25.5,
                                rest_ms=1., threshold_e=-61., input_delay_max=5., min_spikes=2,
                                integration_substeps=sub)
    net = Recording(config)
    net.normalize()
    images = np.random.default_rng(42).integers(50, 256, (4, 28))
    ids = [22, 746, 2, 6]
    state = net.state_digest()
    observed = lif_timing.trace(net, images, ids, seed=315)
    assert state == net.state_digest()
    counts = lif_timing.counts(observed, 5)
    for i, (row, image) in enumerate(zip(ids, images, strict=True)):
        net.reset_transients()
        for attempt in range(config.max_attempts):
            net.record = []
            key = np.random.SeedSequence([315, row, attempt])
            tape = ref.poisson_tape(image, config, seed=key, attempt=attempt)
            start = net.step_count * config.dt
            expected, _, _ = net.advance(tape)
            if expected.sum() >= config.min_spikes:
                break
            net.rest()
        assert observed["attempts"][i] == attempt + 1
        np.testing.assert_array_equal(expected, counts[i])
        a, b = observed["indptr"][i:i+2]
        pairs = list(zip(observed["cells"][a:b], observed["ticks"][a:b], strict=True))
        assert pairs == [(j, round((now-start)*sub/config.dt)-1) for j, now in net.record]


def test_counts_and_half_windows_are_consistent():
    t = readout.Timeline(events(), 3)
    np.testing.assert_array_equal(t.counts, [[2, 1, 1], [1, 1, 0]])
    np.testing.assert_array_equal(t.features("halves"), [[1, 1, 1, 1, 0, 0], [0, 1, 0, 1, 0, 0]])
    np.testing.assert_array_equal(t.features("first"), [[1, 0, 1], [0, 1, 0]])
    assert t.rank[0] == t.rank[1] == 1/6
    assert t.features("latency")[0, 0] == t.features("latency")[0, 2]
    assert t.features("latency")[1, 2] == 0
    assert t.features("latency")[0, 1] == pytest.approx(np.exp(-1001/1600))
    with pytest.raises(ValueError, match="Unknown"):
        t.features("unlisted")


@pytest.mark.parametrize("mode", ["early_rank", "early_time", "late_rank", "late_time"])
def test_temporal_redistribution_preserves_mass_and_direction(mode):
    t = readout.Timeline(events(), 3)
    weighted = t.features(mode)
    np.testing.assert_allclose(weighted.sum(1), t.counts.sum(1))
    assert bool(weighted[1, 1] > weighted[1, 0]) == mode.startswith("early")


def test_shuffle_reassigns_times_within_image_only():
    data = events()
    original = data["cells"].copy()
    a = readout.Timeline(data, 3, shuffle=42)
    b = readout.Timeline(data, 3, shuffle=42)
    np.testing.assert_array_equal(a.cells, b.cells)
    np.testing.assert_array_equal(original, data["cells"])
    assert not np.array_equal(a.cells, original)
    np.testing.assert_array_equal(a.counts, lif_timing.counts(dict(data, cells=a.cells), 3))
    np.testing.assert_array_equal(a.t, data["ticks"])


@pytest.mark.parametrize("field,bad", [("ticks", [0, 2, 1, 8, 0, 1]),
                                        ("ticks", [0, 1, 2, 3, 0, 5600]),
                                        ("cells", [-1, 0, 0, 1, 1, 2]),
                                        ("indptr", [0, 0, 6])])
def test_reject_corrupt_traces(field, bad):
    data = events()
    data[field] = np.asarray(bad)
    with pytest.raises(ValueError):
        readout.Timeline(data, 3)


def test_log_frequencies_use_all_classes_and_abstain_on_silence():
    train = np.eye(10)*4
    train[2, 1] = 2
    table = np.exp(readout.log_frequencies(train, np.arange(10)))
    np.testing.assert_allclose(table.sum(0), 1)
    assert table[1, 2] == pytest.approx(2.1 / 7)
    assert readout.decode(train, np.arange(10), np.vstack((np.eye(10), np.zeros(10)))).tolist() == [
        *range(10), -1]
    with pytest.raises(ValueError):
        readout.log_frequencies(train, np.zeros(10, int))
    with pytest.raises(ValueError):
        readout.decode(train, np.arange(10), -train)


def test_temporal_selection_is_shared_and_excludes_controls():
    sizes = {w: {k: {"mean": .75} for k in (*readout.TIMING, "logistic")} for w in [200, 400]}
    sizes[200]["first"]["mean"] = .9
    sizes[400]["halves"]["mean"] = .96
    sizes[400]["logistic"]["mean"] = 1.
    chosen, means = readout.select(sizes)
    assert chosen == "halves" and "logistic" not in means


def test_temporal_claim_requires_both_controls():
    y = np.arange(10)
    r = dict(count=y+0, purity=y+0, first=y+0, shuffled=y+0, logistic=y+0)
    r["count"][0] = 9
    s = readout.summarize([r]*3, y, "first")
    assert s["first"]["minus_count"]["registered_positive_criterion_met"]
    assert not s["timing_confirmed"]
    r["shuffled"][1] = 8
    assert readout.summarize([r]*3, y, "first")["timing_confirmed"]


def test_reject_overlap_and_non_training_ids():
    data = dict(train_ids=np.arange(5000), validation_ids=np.arange(5000, 10000),
                extra_ids=np.arange(10000, 35000), excluded_ids=np.arange(35000, 37800))
    assert len(study.blocked_rows(data)) == 37800
    for value in (0, 60000):
        data["excluded_ids"][-1] = value
        with pytest.raises(ValueError):
            study.blocked_rows(data)


def test_confirmation_fails_before_loading_images_without_valid_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "fresh", lambda *_: pytest.fail("No fresh images yet"))
    (tmp_path / "selection.json").write_text("{}")
    with pytest.raises(ValueError, match="Lock"):
        study.run("confirm", None, None, tmp_path, tmp_path)
    (tmp_path / "plan.json").write_text("{}")
    monkeypatch.setattr(study, "screening", lambda *_: ({"changed": True}, None, None))
    with pytest.raises(ValueError, match="differs"):
        study.run("confirm", None, None, tmp_path, tmp_path)
    assert json.loads((tmp_path / "plan.json").read_text()) == {}


def test_read_only_cache_requires_files(tmp_path):
    class Dummy:
        @staticmethod
        def state_digest():
            return "dummy"
    with pytest.raises(FileNotFoundError):
        cache.event_cache(tmp_path / "missing", Dummy(), np.eye(3), np.arange(3), 1, "abc", verify=True)


def test_full_protocol_and_exact_replay_on_synthetic_events(tmp_path, monkeypatch):
    labels = np.tile(np.arange(10), 2)
    responses = dict(indptr=np.arange(21), cells=labels, ticks=np.full(20, 10), attempts=np.ones(20, int))
    models = {(w, seed): (None, responses) for w in cache.WIDTHS for seed in study.vote.SEEDS}
    monkeypatch.setattr(study, "sources", lambda: {"synthetic": True})
    selection = {"chosen": "early_time", "sources": study.sources()}
    monkeypatch.setattr(study, "screening", lambda *_: (selection, models, {"train_y": labels}))
    monkeypatch.setattr(study, "refinement", lambda *_: (None, {}))
    (tmp_path / "summary.json").write_text("{}")
    monkeypatch.setattr(study, "fresh", lambda *_: (np.eye(20), labels, np.arange(20), np.arange(20, 30)))

    def simulate(path, *args, verify):
        if not verify:
            path.write_bytes(b"synthetic")
        return responses, lif_timing.counts(responses, int(path.name.split("_")[0]))

    monkeypatch.setattr(cache, "event_cache", simulate)
    args = (None, None, tmp_path, tmp_path)
    study.run("screen", *args)
    assert not (tmp_path / "plan.json").exists()
    study.run("lock", *args)
    assert not (tmp_path / "fresh").exists()
    report = study.run("confirm", *args)
    assert report["models"]["200"]["count"]["mean"] == 1
    assert not report["models"]["400"]["timing_confirmed"]
    assert report == study.run("confirm", *args)
    (tmp_path / "fresh" / "200_301.npz").write_bytes(b"mutated")
    with pytest.raises(ValueError, match="cache changed"):
        study.run("confirm", *args)


def test_likelihood_equals_multinomial_naive_bayes_on_counts():
    from sklearn.naive_bayes import MultinomialNB
    rng = np.random.default_rng(42)
    labels = np.repeat(np.arange(10), 3)
    train = rng.integers(0, 7, (len(labels), 11))
    test = rng.integers(0, 7, (50, 11))
    fitted = MultinomialNB(alpha=.1, fit_prior=False).fit(train, labels)
    np.testing.assert_allclose(readout.log_frequencies(train, labels), fitted.feature_log_prob_.T)
    np.testing.assert_array_equal(readout.decode(train, labels, test), fitted.predict(test))


def test_unsupported_classes_are_counted_only_after_inference():
    train = np.eye(10)
    test = train[[0, 0, 3]]
    labels = np.arange(10)
    truth = np.array([0, 1, 2])
    decisions = dict(purity=np.array([0, 0, 3]), count=np.array([0, 1, 3]))
    summary = readout.missing_support(train, labels, test, truth, decisions)
    assert summary == {"unsupported": 2, "recovered": 1}
    with pytest.raises(ValueError, match="unsupported"):
        readout.missing_support(train, labels, test, truth, dict(decisions, purity=truth))
