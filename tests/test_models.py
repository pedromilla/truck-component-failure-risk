"""Model helpers: probability conversions, prior-shift calibration, metrics, model directions."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from fleethealth import models as M
from fleethealth.features import feature_names


def test_survival_and_window_probabilities_round_trip() -> None:
    p = np.array([[0.6, 0.2, 0.1, 0.06, 0.04], [1.0, 0, 0, 0, 0]])
    s = M.survival_from_probs(p)
    assert s[0].tolist() == pytest.approx([0.96, 0.90, 0.80, 0.60])
    assert np.allclose(M.probs_from_survival(s), p)


def test_prior_shift_recovers_a_known_bias() -> None:
    rng = np.random.default_rng(0)
    base = rng.dirichlet(np.ones(5) * 2, size=5_000)
    true_bias = np.array([0.0, -1.0, 0.5, 0.0, 1.0])
    shifted = M.apply_prior_shift(base, true_bias)
    y = np.array([rng.choice(5, p=row) for row in shifted])
    est = M.fit_prior_shift(base, y)
    assert est == pytest.approx(true_bias, abs=0.15)
    assert np.allclose(M.apply_prior_shift(base, est).sum(axis=1), 1)


def test_calibration_error_and_weighted_cost() -> None:
    y = np.array([0, 0, 1, 4])
    perfect = np.eye(5)[y]
    assert M.calibration_error(perfect, y, bins=2) == pytest.approx(0.0)
    assert M.weighted_cost(y, perfect, np.ones(4)) == 0.0
    never = np.tile([1.0, 0, 0, 0, 0], (4, 1))
    assert M.weighted_cost(y, never, np.array([1, 1, 1, 1.0])) == pytest.approx((200 + 500) / 4)


def _cut_points(n: int = 1500, seed: int = 0) -> pl.DataFrame:
    """Synthetic cut points: the first counter's rate drives the hazard; all features present."""
    from fleethealth.ingest import COUNTERS

    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    time = rng.exponential(60 / np.exp(1.2 * x))
    censor = rng.uniform(20, 200, n)
    duration = np.minimum(time, censor)
    event = (time <= censor).astype(np.int8)
    window = np.select(
        [duration <= 6, duration <= 12, duration <= 24, duration <= 48], [4, 3, 2, 1], 0
    )
    window = np.where((event == 0) & (duration <= 48), -1, window)
    cols = {f"{c}_rate": rng.normal(size=n) for c in COUNTERS}
    cols[f"{COUNTERS[0]}_rate"] = x
    frame = pl.DataFrame(cols).with_columns(
        vehicle_id=pl.Series(np.arange(n), dtype=pl.Int32),
        time_step=pl.Series(rng.uniform(10, 300, n)),
        duration=pl.Series(duration.astype(np.float32)),
        event=pl.Series(event),
        window_class=pl.Series(window, dtype=pl.Int8),
        weight=pl.lit(1.0, pl.Float32),
    )
    return frame.with_columns(
        pl.when(pl.col("window_class") < 0)
        .then(None)
        .otherwise(pl.col("window_class"))
        .alias("window_class")
    )


@pytest.mark.parametrize("name", ["lightgbm", "xgboost_aft"])
def test_models_rank_the_planted_risk(name: str) -> None:
    rows = _cut_points()
    assert "171_0_rate" in feature_names(rows)
    cfg = M.ModelConfig(lgbm_rounds=60, xgb_rounds=60)
    train, test = rows[:1000], rows[1000:]
    probs = M.FACTORY[name](cfg).fit(train).window_probs(test)
    assert probs.shape == (test.height, 5) and np.allclose(probs.sum(axis=1), 1, atol=1e-6)
    risk = 1 - probs[:, 0]
    assert np.corrcoef(risk, test["171_0_rate"].to_numpy())[0, 1] > 0.3  # higher x, higher risk
    metrics = M.survival_metrics(train, test, probs)
    assert metrics["uno_c"] > 0.6


def test_lightgbm_contributions_are_additive() -> None:
    rows = _cut_points(600)
    model = M.LightGBMWindows(M.ModelConfig(lgbm_rounds=30)).fit(rows)
    contrib = model.contributions(rows.head(20))
    raw = model.booster.predict(rows.head(20).select(model.names).to_numpy(), raw_score=True)
    assert np.allclose(contrib.sum(axis=1), raw[:, 4] - raw[:, 0], atol=1e-4)
