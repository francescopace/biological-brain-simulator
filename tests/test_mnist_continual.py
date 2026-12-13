"""Pairing, trigger boundaries and readout isolation for the continual pilot."""

import copy

import numpy as np
import pytest

from examples import mnist_continual as study, mnist_continual_score as score


@pytest.mark.parametrize("seed", study.SHIFTS)
def test_stream_changes_exactly_half_of_each_block_after_the_shift(seed):
    labels = np.repeat(np.arange(10), 500)
    data = dict(pool_y=labels, pool_ids=np.arange(len(labels)),
                pool_X=np.arange(len(labels) * 12).reshape(len(labels), 12))
    changed, ids = study.stream(data, seed, change=True)
    control, familiar = study.stream(data, seed, change=False)
    shift = study.SHIFTS[seed]
    assert len(set(ids)) == len(set(familiar)) == 1600
    assert np.all(labels[familiar] < 5)
    assert np.all(labels[ids[:shift]] < 5)
    new = labels[ids] >= 5
    assert np.all(new[shift:].reshape(-1, 100).sum(1) == 50)
    np.testing.assert_array_equal(changed[~new], control[~new])
    assert not new[24::50].any()
    np.testing.assert_array_equal(np.sort(changed[24::50], axis=1), data["pool_X"][ids[24::50]])
    assert [new[:shift+2*k].sum() for k in study.CHECKS] == [0, 100, 300]


def test_coverage_credits_only_responsive_cells_and_requires_a_full_block():
    window = study.Coverage()
    for i in range(study.BLOCK):
        counts = np.array([int(i >= 3), 1])
        window.observe(np.array([[True, False]]), counts, np.eye(2))
    assert window.finish() == dict(coverage=.97, support=3, weak=3, drop=None)
    with pytest.raises(ValueError, match="Missing"):
        window.finish()
    for _ in range(study.BLOCK):
        window.observe(np.array([[True, False]]), np.zeros(2), np.eye(2))
    assert window.finish()["coverage"] == 0.
    for _ in range(study.BLOCK):
        window.observe(np.array([[False, False]]), np.ones(2), np.eye(2))
    assert window.finish() == dict(coverage=0., support=0, weak=100, drop=.485)


def test_activity_and_fallback_birth_are_distinct():
    event = {"drop": .02, "support": 3}
    assert study.decision(400, event) is None
    assert study.decision(500, event) == "trigger"
    assert study.decision(500, dict(event, support=2)) is None
    assert study.decision(1300, dict(event, drop=.019)) == "forced"
    assert study.decision(1300, event) == "trigger"


def _events(trigger_at):
    rows = []
    for end in range(100, 1601, 100):
        observation = None
        if end <= trigger_at:
            observation = dict(coverage=.25 if end == trigger_at else .5, weak=3,
                               drop=None if end < 300 else (.25 if end == trigger_at else 0.), support=3)
        rows.append(dict(end=end, n=100 if end <= trigger_at else 120, attempts=101,
                         observation=observation, birth="trigger" if end == trigger_at else None))
    return rows


def test_a_birth_right_at_transition_is_a_false_alarm():
    events = _events(600)
    early = score.audit_events(events, "adaptive", 600)
    assert early["false_trigger"] and early["false_windows"] == 2 and early["delay"] is None
    assert early["work"] == 101 * (6 * 100 + 10 * 120)
    after = score.audit_events(events, "adaptive", 500)
    assert not after["false_trigger"] and after["false_windows"] == 1 and after["delay"] == 100
    assert score.audit_events(events, "no_change", 500)["false_trigger"]


@pytest.mark.parametrize("field,value", [("birth", "forced"), ("n", 120), ("end", 601),
                                          ("observation", None), ("attempts", 99)])
def test_invalid_stream_log_is_rejected(field, value):
    events = _events(600)
    events[5][field] = value
    with pytest.raises(ValueError):
        score.audit_events(events, "adaptive", 600)


def test_retention_ignores_new_votes_and_reassigned_neurons():
    y = np.arange(10)
    data = {"train_y": y, "validation_y": y}
    original = np.eye(10)[:, :5]
    before, assignment = score.measure(original, original, data, {"predictions": y}, None)
    assert before["familiar"] == 1.
    new = np.column_stack((original[:, ::-1], np.eye(10) * 100))
    after, frozen = score.measure(new, new, data, {"predictions": y}, assignment)
    assert after["familiar"] == .2
    assert after["novel"] == after["familiar_joint"] == 1.
    np.testing.assert_array_equal(frozen, np.arange(5))


def test_adaptation_and_controls_keep_timepoints_together():
    y = np.arange(10)
    check = dict(novel=1., familiar=1., familiar_joint=1.,
                 retained_votes=y[:5].tolist(), joint_votes=y.tolist())
    run = dict(wall_s=1., cpu_s=1., peak_mib=1., work=100, attempts=1, false_trigger=False,
               false_windows=2, adaptation=1., retention=0.,
               checks={str(k): copy.deepcopy(check) for k in study.CHECKS})
    runs = [{arm: copy.deepcopy(run) for arm in study.ARMS} for _ in study.SHIFTS]
    for row in runs:
        row["preset"]["checks"]["100"]["joint_votes"][9] = 4
        row["preset"]["checks"]["100"]["novel"] = .8
        row["preset"]["adaptation"] = .9
    result = score.summarize(runs, y)
    assert result["criteria_met"] and result["adaptation"]["mean_gain_pp"] == 10.
    assert result["opportunities"] == 6 and result["pre_shift_windows"] == 6
    runs[1]["no_change"]["false_trigger"] = True
    assert not score.summarize(runs, y)["gates"]["specificity"]
