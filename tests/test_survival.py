"""Survival helpers: window probabilities, cost-optimal classes, design matrix, model fits."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from fleethealth import survival as S
from fleethealth.costs import COST_MATRIX


def test_window_probabilities_from_a_cdf() -> None:
    cdf = np.array([[0.1, 0.2, 0.3, 0.5], [0.0, 0.0, 0.0, 0.0], [0.3, 0.2, 0.4, 0.4]])
    p = S.window_probs_from_cdf(cdf)
    assert np.allclose(p.sum(axis=1), 1.0) and (p >= 0).all()
    assert p[0].tolist() == pytest.approx([0.5, 0.2, 0.1, 0.1, 0.1])
    assert p[1].tolist() == pytest.approx([1, 0, 0, 0, 0])
    assert p[2, 3] == pytest.approx(0.0)  # a decreasing CDF is made monotone


def test_weibull_window_probabilities_grow_with_age_when_beta_above_one() -> None:
    young, old = S.weibull_window_probs(2.4, 700.0, np.array([50.0, 600.0]))
    assert young[0] > old[0]  # more likely to survive the next 48 units when young
    memoryless = S.weibull_window_probs(1.0, 100.0, np.array([10.0, 300.0]))
    assert np.allclose(memoryless[0], memoryless[1])  # beta = 1: age does not matter


def test_bayes_classes_minimize_expected_cost() -> None:
    sure_ok = np.array([[1.0, 0, 0, 0, 0]])
    sure_fail = np.array([[0, 0, 0, 0, 1.0]])
    assert S.bayes_classes(sure_ok)[0] == 0 and S.bayes_classes(sure_fail)[0] == 4
    # A 5 % risk of failing within 6 units already justifies an alarm: 0.05 x 500 > 0.95 x 10.
    small_risk = np.array([[0.95, 0, 0, 0, 0.05]])
    assert S.bayes_classes(small_risk)[0] == 4
    expected = small_risk @ COST_MATRIX
    assert expected.argmin() == 4


def _rows(n_vehicles: int = 400, seed: int = 0) -> pl.DataFrame:
    """Synthetic cut points: risk rises with 171_0_rate; two specification categories."""
    rng = np.random.default_rng(seed)
    data = {c: rng.normal(size=n_vehicles) for c in S.COX_FEATURES}
    risk = np.exp(1.0 * data["171_0_rate"])
    duration = rng.exponential(100 / risk)
    event = (duration < 150).astype(int)
    frame = pl.DataFrame(data).with_columns(
        vehicle_id=pl.Series(np.arange(n_vehicles), dtype=pl.Int32),
        duration=pl.Series(np.minimum(duration, 150.0)),
        event=pl.Series(event),
        weight=pl.lit(1.0),
        window_class=pl.Series(np.where(duration < 6, 4, 0), dtype=pl.Int8),
        **{
            f"spec_{i}": pl.Series(rng.integers(0, 2, n_vehicles), dtype=pl.Int16) for i in range(8)
        },
    )
    return frame.with_columns(pl.col("171_0_rate").alias("171_0_rate"))


def test_design_standardizes_and_encodes_specifications() -> None:
    rows = _rows()
    d = S.Design.fit(rows, min_share=0.01)
    x = d.transform(rows)
    assert abs(x["171_0_rate"].mean()) < 1e-9 and abs(x["171_0_rate"].std() - 1) < 0.01
    assert "spec_0_cat1" in x.columns or "spec_0_cat0" in x.columns
    with_null = rows.with_columns(pl.lit(None, pl.Float64).alias("time_step"))
    assert (d.transform(with_null)["time_step"] == 0).all()  # missing -> training mean


def test_cox_recovers_the_direction_of_risk() -> None:
    pytest.importorskip("lifelines")
    rows = _rows()
    d = S.Design.fit(rows, 0.01)
    cph = S.fit_cox(rows, d)
    assert cph.summary.loc["171_0_rate", "coef"] > 0.5
    probs = S.cox_window_probs(cph, d, rows.head(5))
    assert probs.shape == (5, 5) and np.allclose(probs.sum(axis=1), 1)


def test_one_cut_per_vehicle_and_reference_costs() -> None:
    rows = pl.concat([_rows(10), _rows(10, seed=1)])
    one = S.one_cut_per_vehicle(rows)
    assert one["vehicle_id"].n_unique() == one.height == 10
    y = np.array([0, 0, 4])
    ref = S.reference_costs(y)
    assert ref["always_0"] == 500 and ref["always_4"] == 20


def test_kaplan_meier_and_logrank_on_toy_fleet() -> None:
    pytest.importorskip("lifelines")
    rng = np.random.default_rng(3)
    n = 600
    spec = np.where(np.arange(n) < 300, "Cat0", "Cat1")
    life = np.where(spec == "Cat0", rng.weibull(2.0, n) * 300, rng.weibull(2.0, n) * 150)
    v = pl.DataFrame(
        {
            "vehicle_id": np.arange(n),
            "duration": np.minimum(life, 400.0),
            "event": (life < 400).astype(int),
            **{f"Spec_{i}": spec for i in range(8)},
        }
    )
    km = S.km_curves(v, grid=(0.0, 100.0, 200.0))
    fleet = km.filter(pl.col("spec") == "fleet")
    assert fleet["survival"].to_list()[0] == pytest.approx(1.0)
    assert fleet["survival"].is_sorted(descending=True)
    tests = S.logrank_by_spec(v)
    assert tests[0]["p_value"] < 1e-6
    w = S.fit_weibull(v)
    assert 1.5 < w["beta"] < 2.6
