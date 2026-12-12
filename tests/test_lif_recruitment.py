"""Unlabelled spike selection for growing conductance-LIF networks."""

import numpy as np

from examples.lif_recruitment import Window


def test_only_firing_cells_count_for_coverage_and_no_input_is_ignored():
    window = Window()
    tape = np.array([[True, False], [True, False]])
    weights = np.eye(2)
    window.observe(tape, np.array([1, 0]), weights)
    window.observe(tape & False, np.zeros(2), weights)
    assert not window.candidates
    window.observe(tape, np.array([0, 4]), weights)
    window.observe(tape[:1], np.zeros(2), weights)
    np.testing.assert_array_equal(window.candidates, [[1., 0.], [1., 0.]])
    assert window.select(25) == []


def test_recruitment_prioritizes_common_patterns_and_ignores_outliers():
    window = Window()
    weights = np.zeros((3, 1))
    for channel, repeats in enumerate((3, 1, 6)):
        tape = np.eye(3, dtype=bool)[[channel]]
        for _ in range(repeats):
            window.observe(tape, np.ones(1), weights)
    assert window.select(0) == []
    np.testing.assert_array_equal(window.select(1), [[0., 0., 1.]])
    np.testing.assert_array_equal(window.select(25), [[0., 0., 1.], [1., 0., 0.]])


def test_an_observation_belongs_to_at_most_one_group():
    # The central pattern is close to each flank. Greedy coverage uses
    # all five observations once, even though several groups overlap.
    window = Window()
    for pattern in [[1, 0], [1, 0], [1, 1], [0, 1], [0, 1]]:
        window.observe(np.asarray([pattern], dtype=bool), np.zeros(1), np.ones((2, 1)))
    np.testing.assert_allclose(window.select(10), [[(2 + 1 / np.sqrt(2)) / 5] * 2])


def test_imprint_only_modifies_new_columns_and_respects_the_weight_bound():
    bank = np.full((4, 2), .25)
    patterns = [np.array([2., 0., 0., 0.]), np.array([0., .5, .5, 0.])]
    weights = Window.imprint(bank, patterns, 1.)
    np.testing.assert_array_equal(bank, np.full((4, 2), .25))
    np.testing.assert_allclose(weights.sum(axis=0), [1., 1.])
    np.testing.assert_allclose(weights[:, 0], [.5125, .1625, .1625, .1625])
    np.testing.assert_allclose(weights[:, 1], [.1625, .3375, .3375, .1625])
    np.testing.assert_array_equal(Window.imprint(bank, patterns, .4), np.minimum(weights, .4))
