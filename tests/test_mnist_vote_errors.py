import numpy as np
import pytest

from examples import mnist_vote_errors as errors


def test_positive_candidates_only_and_stable_ties():
    scores = np.zeros((6, 10))
    scores[0, [4, 9]] = 5, 5   # Tie goes to 4, with 9 a real runner-up.
    scores[1, 4] = 4           # No second-place credit for 0 with no votes.
    scores[2, [9, 4, 8]] = 4, 1, 3
    scores[3, [4, 9]] = 4, 3
    scores[4, [9, 4]] = 2, 1
    row = errors.diagnose(scores, [9, 0, 4, 4, 8, 0])
    assert row["correct"] == row["second"] == row["lower"] == 1
    assert row["missing"] == 3 and row["abstained"] == 1
    assert row["ties"] == row["close"] == row["close_errors"] == 1
    assert row["errors_49"] == 2 and row["second_49"] == 1 and row["missing_49"] == 0
    assert row["candidates_49"] == 3 and row["correct_49"] == 1
    assert row["confusion"][0][-1] == 1 and row["confusion"][9][4] == 1
    assert row["confusion"][4][9] == 1


def test_margin_uses_relative_difference_and_counts_single_winners():
    scores = np.zeros((3, 10))
    scores[:, :2] = [[11, 9], [.11, .09], [0, 12]]
    row = errors.diagnose(scores, [0, 1, 0])
    assert row["close"] == 2 and row["close_errors"] == 1
    assert row["missing"] == 1 and row["abstained"] == 0


def test_asymmetric_overlap_and_cell_weighting():
    counts = np.zeros((4, 10))
    counts[:, [4, 9]] = [[3, 1], [20, 0], [2, 3], [0, 0]]
    result = errors.selectivity(counts)
    assert result["unassigned"] == 1
    assert result["mean_purity"] == pytest.approx((.75 + 1 + .6) / 3)
    assert result["by_assignment"][4]["cells"] == 2
    assert result["by_assignment"][4]["mean_share"][9] == .125
    assert result["by_assignment"][9]["mean_share"][4] == .4
    assert result["by_assignment"][0]["mean_share"] is None


def test_reconstructed_scores_match_existing_votes():
    train = np.zeros((10, 4), dtype=int)
    train[4] = [8, 5, 0, 0]
    train[9] = [0, 4, 5, 0]
    valid = np.array([[8, 0, 5, 100], [0, 0, 0, 1]])
    scores, counts = errors.responses(train, np.arange(10), valid)
    np.testing.assert_array_equal(counts, train.T)
    np.testing.assert_array_equal(scores["equal"][:, 4], [4, 0])
    np.testing.assert_allclose(scores["purity"][:, 4], [8 / (1 + 5/9), 0])
    assert scores["equal"][0].argmax() == 9
    assert scores["purity"][0].argmax() == 4
    assert not scores["purity"][1].any()


@pytest.mark.parametrize("scores,labels", [
    (np.ones((2, 10)), [0]), (np.ones((1, 9)), [0]), (np.ones((1, 10)), [-1]),
    (-np.ones((1, 10)), [0]), (np.full((1, 10), np.nan), [0]),
])
def test_bad_votes_are_rejected(scores, labels):
    with pytest.raises(ValueError):
        errors.diagnose(scores, labels)


def test_rejects_mismatched_images_before_comparing_networks(tmp_path, monkeypatch):
    def fake(source, size):
        return {}, {"train_ids": [size]}, {"plan_sha256": "abc"}

    monkeypatch.setattr(errors.vote, "checkpoints", fake)
    monkeypatch.setattr(errors.pilot, "read", lambda _: {"parents": ["abc"]})
    with pytest.raises(ValueError, match="matched"):
        errors.run(tmp_path, tmp_path, tmp_path)
    assert not (tmp_path / "summary.json").exists()
