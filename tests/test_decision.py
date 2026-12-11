"""Inspection rules: Bayes, threshold and capacity, on synthetic probabilities."""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import polars as pl
import pytest

from fleethealth import decision as D
from fleethealth.costs import challenge_cost
from fleethealth.survival import bayes_classes


@pytest.fixture()
def probs() -> np.ndarray:
    rng = np.random.default_rng(0)
    p = rng.dirichlet([40, 0.5, 0.4, 0.3, 0.3], size=2_000)
    return p / p.sum(axis=1, keepdims=True)


def test_bayes_rule_matches_the_cost_minimizer(probs) -> None:
    assert (D.bayes_decisions(probs) == bayes_classes(probs)).all()
    o = D.options(probs)
    inspect = D.bayes_decisions(probs) >= 1
    assert (inspect == (o["saving"] > 0)).all()


def test_threshold_extremes(probs) -> None:
    assert (D.threshold_decisions(probs, 1.01) == 0).all()
    everyone = D.threshold_decisions(probs, 0.0)
    assert (everyone >= 1).all() and (everyone == D.options(probs)["alarm_class"]).all()


def test_capacity_caps_inspections_and_converges_to_bayes(probs) -> None:
    costs = []
    for k in (0, 10, 100, 500, 2_000):
        pred = D.capacity_decisions(probs, k)
        assert (pred >= 1).sum() <= k
        costs.append(D.expected_cost(probs, pred))
    assert all(a >= b - 1e-9 for a, b in pairwise(costs))
    assert (D.capacity_decisions(probs, len(probs)) == D.bayes_decisions(probs)).all()


def test_capacity_picks_the_largest_savings(probs) -> None:
    pred = D.capacity_decisions(probs, 10)
    saving = D.options(probs)["saving"]
    assert set(np.flatnonzero(pred)) == set(
        np.argsort(-saving)[:10][saving[np.argsort(-saving)[:10]] > 0]
    )


def test_summary_counts_and_cost() -> None:
    p = np.array([[0.99, 0, 0, 0, 0.01], [0.1, 0, 0, 0, 0.9], [1.0, 0, 0, 0, 0]])
    y = np.array([0, 4, 1])
    pred = D.bayes_decisions(p)
    s = D.summarize(p, y, pred)
    assert s["realized_cost"] == challenge_cost(y, pred)
    assert s["failures"] == 2 and s["failures_caught"] == int(pred[1] >= 1)
    assert s["false_alarms"] == int(pred[0] >= 1)


def test_best_threshold_breaks_ties_toward_fewer_checks() -> None:
    curve = pl.DataFrame({"threshold": [0.01, 0.02, 0.05], "realized_cost": [10, 8, 8]})
    assert D.best_threshold(curve) == 0.05


def test_capacity_rows_report_marginal_saving() -> None:
    cap = [
        {
            "capacity": 0,
            "inspections": 0,
            "failures_caught": 0,
            "failures": 5,
            "realized_cost": 1000,
        },
        {
            "capacity": 10,
            "inspections": 10,
            "failures_caught": 2,
            "failures": 5,
            "realized_cost": 600,
        },
        {
            "capacity": 20,
            "inspections": 10,
            "failures_caught": 2,
            "failures": 5,
            "realized_cost": 600,
        },
    ]
    rows = D.capacity_rows(cap, fleet=40)
    assert rows[0].endswith("| — |") and "| 40.0 |" in rows[1] and rows[2].endswith("| — |")
    assert "| 10 | 25.0% |" in rows[1] and "| 20 | 50.0% |" in rows[2]
