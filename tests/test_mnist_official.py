"""Exercise the official protocol on synthetic arrays without opening MNIST."""

import json

import numpy as np
import pytest

from examples import mnist_official as final


def test_official_requires_an_existing_plan(tmp_path, monkeypatch):
    def forbidden(*args):
        pytest.fail("No study or test data should be opened")

    monkeypatch.setattr(final, "prepare", forbidden)
    monkeypatch.setattr(final, "canonical_test", forbidden)
    with pytest.raises(ValueError, match="plan"):
        final.run("test", None, None, None, tmp_path, 1)
    with pytest.raises(ValueError, match="Choose"):
        final.run("typo", None, None, None, tmp_path, 1)


@pytest.mark.parametrize("chosen", ["equal", "purity", "fisher"])
def test_only_confirmed_rule_joins_reference(tmp_path, monkeypatch, chosen):
    for folder in ("compact", "votes"):
        path = tmp_path / folder
        path.mkdir()
        (path / "summary.json").write_text("{}")
    values = {"train_ids": np.arange(10), "train_y": np.arange(10)}
    monkeypatch.setattr(final, "compact_summary", lambda *args: {})
    monkeypatch.setattr(final.vote, "run", lambda *a, **k: dict(adopted=chosen))
    monkeypatch.setattr(final.vote, "checkpoints", lambda p, w: (w, values, str(w)))
    monkeypatch.setattr(final.vote, "_fingerprint", lambda: {})
    lock, models, _ = final.prepare(None, tmp_path / "compact", tmp_path / "votes")
    assert lock["methods"] == (["equal"] if chosen == "equal" else ["equal", chosen])
    assert lock["primary"] == chosen and models == {200: 200, 400: 400}
    assert lock["rows"] == [60000, 70000]


def test_test_stage_rejects_changes_before_evaluation(tmp_path, monkeypatch):
    def forbidden(*args):
        pytest.fail("Access to test data before confirming selection")

    lock = dict(primary="purity", methods=["equal", "purity"])
    monkeypatch.setattr(final, "prepare", lambda *args: (lock, {}, {}))
    monkeypatch.setattr(final, "canonical_test", forbidden)
    final.run("plan", None, None, None, tmp_path, 1)
    lock["primary"] = "equal"
    with pytest.raises(ValueError, match="differs"):
        final.run("test", None, None, None, tmp_path, 1)


def test_end_to_end_synthetic_scores_pair_populations_and_replay(tmp_path, monkeypatch):
    lock = dict(primary="equal", methods=["equal"])
    labels, x = np.arange(10), np.eye(10, dtype=int)
    models = {w: {seed: (w, x, None) for seed in final.vote.SEEDS} for w in final.WIDTHS}
    monkeypatch.setattr(final, "prepare", lambda *a: (lock, models, {"train_y": labels}))
    monkeypatch.setattr(final, "canonical_test", lambda data: (x, labels, labels + 60000, 0))

    def responses(path, width, images, ids, seed, digest, expected):
        if expected is not None:
            assert final.pilot.sha(path) == expected
        path.write_text(str(width))
        out = images.copy()
        if width == 200:
            out[0] = 0
        return out

    monkeypatch.setattr(final.vote, "responses", responses)
    args = (None, None, None, tmp_path, 2)
    final.run("plan", *args)
    report = final.run("test", *args)
    assert report["models"]["200"]["equal"]["correct"] == [9, 9, 9]
    assert report["models"]["400"]["equal"]["mean"] == 1
    assert report["smaller_minus_larger"]["equal"]["mean_gain_pp"] == -10
    assert report == final.run("test", *args)
    assert json.loads((tmp_path / "summary.json").read_text()) == report
