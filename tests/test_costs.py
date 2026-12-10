"""Challenge cost matrix and window classes (values from 2024_IDA_challenge_v2.pdf)."""

from __future__ import annotations

import numpy as np
import pytest

from fleethealth import costs


def test_cost_matrix_matches_the_challenge_table() -> None:
    m = costs.COST_MATRIX
    assert m.shape == (5, 5) and (np.diag(m) == 0).all()
    assert m[0, 1:].tolist() == [7, 8, 9, 10]  # unnecessary checks
    assert m[1:, 0].tolist() == [200, 300, 400, 500]  # missed failures
    assert (m[np.tril_indices(5, -1)] >= 200).all()  # any late alarm costs 200 or more
    assert (m[np.triu_indices(5, 1)] <= 10).all()  # any early alarm costs 10 or less


def test_total_cost_sums_cost_per_instance() -> None:
    assert costs.challenge_cost([0, 1, 4], [1, 0, 3]) == 7 + 200 + 200
    assert costs.challenge_cost([2, 2], [2, 2]) == 0
    with pytest.raises(ValueError):
        costs.challenge_cost([0, 5], [0, 0])
    with pytest.raises(ValueError):
        costs.challenge_cost([0, 1], [0])


@pytest.mark.parametrize(
    ("left", "cls"),
    [(100, 0), (48.1, 0), (48, 1), (24.5, 1), (24, 2), (12.1, 2), (12, 3), (6.5, 3), (6, 4),
     (0, 4)],
)  # fmt: skip
def test_window_class_edges(left: float, cls: int) -> None:
    assert costs.window_class([left])[0] == cls


def test_negative_time_left_is_unknown() -> None:
    assert np.isnan(costs.window_class([-1.0])[0])


def test_readout_class_handles_censored_vehicles() -> None:
    steps = np.array([10.0, 60.0, 90.0])
    repaired = costs.readout_class(steps, [100.0] * 3, [1] * 3)
    censored = costs.readout_class(steps, [100.0] * 3, [0] * 3)
    assert repaired.tolist() == [0, 1, 3]
    assert censored[0] == 0 and np.isnan(censored[1:]).all()
