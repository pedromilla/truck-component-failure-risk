"""Features at a cut point: no look-ahead, correct slopes and moments, weighted training rows."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from fleethealth import features as F
from fleethealth.ingest import COUNTERS, HISTOGRAMS, feature_columns


def _readouts(vehicles: dict[int, list[float]], counter_rate: float = 100.0) -> pl.DataFrame:
    """Linear counters (rate x time) and histograms with all mass in the last bin."""
    rows = []
    for vid, times in vehicles.items():
        for t in times:
            row = {"vehicle_id": vid, "time_step": t}
            row |= {c: counter_rate * t for c in COUNTERS}
            for v, n in HISTOGRAMS.items():
                row |= {f"{v}_{i}": (t if i == n - 1 else 0.0) for i in range(n)}
            rows.append(row)
    cols = ["vehicle_id", "time_step", *feature_columns()]
    return pl.DataFrame(rows).select(cols).with_columns(pl.col("vehicle_id").cast(pl.Int32))


def test_slopes_rates_and_acceleration_of_linear_counters() -> None:
    times = [float(t) for t in range(0, 201, 5)]
    f = (
        F.readout_features(_readouts({1: times}))
        .filter(pl.col("time_step") == 200.0)
        .row(0, named=True)
    )
    assert f["171_0_slope_w10"] == pytest.approx(100.0)
    assert f["171_0_slope_w40"] == pytest.approx(100.0)
    assert f["171_0_rate"] == pytest.approx(100.0)
    assert f["171_0_accel"] == pytest.approx(0.0, abs=1e-4)
    assert f["n_readouts"] == len(times) and f["gap"] == pytest.approx(5.0)


def test_histogram_moments() -> None:
    f = F.readout_features(_readouts({1: [10.0, 50.0, 90.0]})).row(-1, named=True)
    assert f["h459_mean"] == pytest.approx(1.0) and f["h459_tail"] == pytest.approx(1.0)
    assert f["h459_std"] == pytest.approx(0.0, abs=1e-3) and f["h459_total"] == pytest.approx(90.0)
    assert f["h459_recent_mean"] == pytest.approx(1.0)
    n = 10
    uniform = pl.DataFrame({f"b{i}": [1.0] for i in range(n)})
    out = uniform.select(F._hist_moments([pl.col(f"b{i}") for i in range(n)], n, "u")).row(0)
    assert out[1] == pytest.approx(0.5) and out[3] == pytest.approx(0.2)


def test_features_never_look_after_the_cut() -> None:
    """Changing every readout after time 100 leaves the features up to time 100 unchanged."""
    times = [float(t) for t in range(0, 201, 5)]
    base = _readouts({1: times, 2: times})
    future = base.with_columns(
        [
            pl.when(pl.col("time_step") > 100).then(pl.col(c) * 7 + 3).otherwise(pl.col(c)).alias(c)
            for c in feature_columns()
        ]
    )
    a = F.readout_features(base).filter(pl.col("time_step") <= 100)
    b = F.readout_features(future).filter(pl.col("time_step") <= 100)
    assert a.equals(b)


def test_missing_values_carry_the_last_reading() -> None:
    r = _readouts({1: [5.0, 10.0, 15.0]}).with_columns(
        pl.when(pl.col("time_step") == 10.0).then(None).otherwise(pl.col("171_0")).alias("171_0")
    )
    filled = F.carry_forward(r)
    assert filled["171_0"].to_list() == [500.0, 500.0, 1500.0]


def test_training_rows_are_weighted_one_per_vehicle() -> None:
    times = [float(t) for t in range(0, 300, 5)]
    feats = F.readout_features(_readouts({1: times, 2: times}))
    tte = pl.DataFrame(
        {
            "vehicle_id": [1, 2],
            "length_of_study_time_step": [300.0, 300.0],
            "in_study_repair": [1, 0],
        },
        schema_overrides={"vehicle_id": pl.Int32},
    )
    rows = F.training_rows(feats, tte, per_vehicle=10)
    counts = dict(rows.group_by("vehicle_id").len().iter_rows())
    assert counts == {1: len(times), 2: 10}  # repaired: every readout; censored: a sample
    sums = rows.group_by("vehicle_id").agg(pl.col("weight").sum())["weight"].to_numpy()
    assert np.allclose(sums, 1.0)
    repaired = rows.filter(pl.col("vehicle_id") == 1)
    assert repaired.filter(pl.col("time_step") == 295.0)["window_class"][0] == 4
    assert repaired.filter(pl.col("time_step") == 100.0)["window_class"][0] == 0
    censored = rows.filter(pl.col("vehicle_id") == 2)
    assert (
        censored.filter(pl.col("duration") <= 48)["window_class"].null_count()
        == censored.filter(pl.col("duration") <= 48).height
    )
    assert rows.equals(F.training_rows(feats, tte, per_vehicle=10))  # seeded


def test_last_rows_take_the_final_readout_and_its_label() -> None:
    feats = F.readout_features(_readouts({1: [5.0, 9.0], 2: [3.0]}))
    labels = pl.DataFrame(
        {"vehicle_id": [1, 2], "class_label": [4, 0]}, schema_overrides={"vehicle_id": pl.Int32}
    )
    last = F.last_rows(feats, labels)
    assert last.select("vehicle_id", "time_step", "window_class").rows() == [
        (1, 9.0, 4),
        (2, 3.0, 0),
    ]
