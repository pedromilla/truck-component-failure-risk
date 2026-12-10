"""Per-vehicle features at a cut point, using only the readouts up to it (step 5.2).

A cut point is a readout: the "present" of a vehicle. Validation and test vehicles end at a random
readout, so their cut is their last one; training vehicles get sampled cut points (below).

Counters and histogram bins are cumulative, so features describe level, rate and change:
- counters: last value, average rate since the start (value / age), recent slopes over windows of
  10 and 40 time units, and acceleration (slope of the last 40 units minus the 40 before);
- histograms: total, normalized mean and spread of the bin index, upper-tail share (top fifth of
  bins), and the mean bin and upper tail of the last 40 units' increments (recent conditions);
- readout history: age (time_step), readouts so far, time since the previous readout;
- specifications: Spec_0..Spec_7 as integer codes (Cat12 -> 12).

Missing values are carried forward within a vehicle (a sensor that skips a readout keeps its last
cumulative value). Every look-back is an as-of join on earlier readouts: nothing from after the cut.
"""

from __future__ import annotations

import logging
from pathlib import Path

import polars as pl
import polars.selectors as cs

from fleethealth.config import PROCESSED, SEED
from fleethealth.costs import readout_class
from fleethealth.ingest import COUNTERS, HISTOGRAMS, SPECS, feature_columns
from fleethealth.schemas import features_schema

log = logging.getLogger(__name__)

WINDOWS = (10.0, 40.0)
RECENT = 40.0  # window of the recent histogram increments and of the acceleration
TAIL_SHARE = 0.2  # upper tail = top fifth of a histogram's bins
CUTS_PER_CENSORED_VEHICLE = 10
KEY = ["vehicle_id", "time_step"]


def carry_forward(readouts: pl.DataFrame) -> pl.DataFrame:
    """Sort and fill missing values with the vehicle's previous readout."""
    cols = feature_columns()
    return readouts.sort(KEY).with_columns(pl.col(cols).forward_fill().over("vehicle_id"))


def _lookback(readouts: pl.DataFrame, cols: list[str], lag: float, suffix: str) -> pl.DataFrame:
    """Values of `cols` at the vehicle's last readout at or before time_step - lag (or null)."""
    left = readouts.select(KEY).with_columns(target=pl.col("time_step") - lag)
    right = readouts.select(
        "vehicle_id",
        pl.col("time_step").alias(f"t{suffix}"),
        *[pl.col(c).alias(c + suffix) for c in cols],
    )
    joined = left.sort("target").join_asof(
        right.sort(f"t{suffix}"),
        left_on="target",
        right_on=f"t{suffix}",
        by="vehicle_id",
        strategy="backward",
        check_sortedness=False,  # sorted by target and time; groups are vehicles
    )
    return joined.drop("target")


def _hist_moments(bins: list[pl.Expr], n: int, name: str) -> list[pl.Expr]:
    """Total, normalized mean and std of the bin index, and the upper-tail share."""
    total = pl.sum_horizontal(bins)
    idx = [i / (n - 1) for i in range(n)]
    mean = pl.sum_horizontal([b * w for b, w in zip(bins, idx, strict=True)]) / total
    var = pl.sum_horizontal([b * w * w for b, w in zip(bins, idx, strict=True)]) / total - mean**2
    k = max(1, round(n * TAIL_SHARE))
    tail = pl.sum_horizontal(bins[-k:]) / total
    return [
        total.alias(f"h{name}_total"),
        mean.alias(f"h{name}_mean"),
        var.clip(lower_bound=0).sqrt().alias(f"h{name}_std"),
        tail.alias(f"h{name}_tail"),
    ]


def readout_features(readouts: pl.DataFrame) -> pl.DataFrame:
    """Features at every readout of every vehicle (one row per readout)."""
    r = carry_forward(readouts)
    counters = list(COUNTERS)
    hist_cols = [c for c in feature_columns() if c not in COUNTERS]
    out = r.select(
        *KEY,
        *counters,
        *[
            (pl.col(c) / pl.col("time_step").clip(lower_bound=0.1)).alias(f"{c}_rate")
            for c in counters
        ],
        pl.int_range(1, pl.len() + 1).over("vehicle_id").alias("n_readouts"),
        (pl.col("time_step") - pl.col("time_step").shift(1).over("vehicle_id")).alias("gap"),
        *[
            e
            for v, n in HISTOGRAMS.items()
            for e in _hist_moments([pl.col(f"{v}_{i}") for i in range(n)], n, v)
        ],
    )
    for w in WINDOWS:
        tag = f"_w{int(w)}"
        back = _lookback(r, counters, w, tag)
        out = out.join(back, on=KEY, how="left")
        dt = pl.col("time_step") - pl.col(f"t{tag}")
        out = out.with_columns(
            [((pl.col(c) - pl.col(c + tag)) / dt).alias(f"{c}_slope{tag}") for c in counters]
        ).drop(f"t{tag}", *[c + tag for c in counters])
    # Acceleration: slope over the last RECENT units minus the slope over the RECENT before.
    prev = _lookback(r, counters, 2 * RECENT, "_p").rename({"t_p": "t_prev"})
    mid = _lookback(r, counters, RECENT, "_m").rename({"t_m": "t_mid"})
    acc = mid.join(prev, on=KEY).select(
        *KEY,
        *[
            ((pl.col(c + "_m") - pl.col(c + "_p")) / (pl.col("t_mid") - pl.col("t_prev"))).alias(
                f"{c}_slope_prev"
            )
            for c in counters
        ],
    )
    out = (
        out.join(acc, on=KEY, how="left")
        .with_columns(
            [
                ((pl.col(f"{c}_slope_w{int(RECENT)}") - pl.col(f"{c}_slope_prev")) / RECENT).alias(
                    f"{c}_accel"
                )
                for c in counters
            ]
        )
        .drop([f"{c}_slope_prev" for c in counters])
    )
    # Recent operating conditions: moments of the histogram increments over the last RECENT units.
    rec = _lookback(r, hist_cols, RECENT, "_r")
    rec = r.select(*KEY, *hist_cols).join(rec, on=KEY, how="left")
    recent_exprs = []
    for v, n in HISTOGRAMS.items():
        inc = [(pl.col(f"{v}_{i}") - pl.col(f"{v}_{i}_r")).clip(lower_bound=0) for i in range(n)]
        mom = _hist_moments(inc, n, f"{v}_recent")
        recent_exprs += [mom[1], mom[3]]  # mean bin and upper tail of the recent increments
    out = out.join(rec.select(*KEY, *recent_exprs), on=KEY, how="left")
    # Float32 halves memory; time_step stays Float64 because it is a join key.
    return out.with_columns(
        (cs.float() - cs.by_name("time_step")).fill_nan(None).cast(pl.Float32)
    ).sort(KEY)


def add_specs(features: pl.DataFrame, specs: pl.DataFrame) -> pl.DataFrame:
    """Specifications as integer codes (Cat12 -> 12), one per vehicle."""
    codes = specs.select(
        "vehicle_id",
        *[pl.col(s).str.strip_prefix("Cat").cast(pl.Int16).alias(s.lower()) for s in SPECS],
    )
    return features.join(codes, on="vehicle_id", how="left")


def training_rows(
    features: pl.DataFrame,
    tte: pl.DataFrame,
    per_vehicle: int = CUTS_PER_CENSORED_VEHICLE,
    seed: int = SEED,
) -> pl.DataFrame:
    """Sampled cut points with survival and window targets, weighted to one vehicle each.

    Validation and test cut each vehicle at one random readout. Here every readout of a repaired
    vehicle is a cut point (they carry the rare classes 1-4) and up to `per_vehicle` random
    readouts of each censored vehicle; `weight` = 1 / (cut points of the vehicle), so weighted
    sums estimate the one-random-readout-per-vehicle setting of the test.
    """
    rows = features.join(tte, on="vehicle_id")
    rank = pl.int_range(pl.len()).shuffle(seed=seed).over("vehicle_id")
    keep = (pl.col("in_study_repair") == 1) | (rank < per_vehicle)
    rows = rows.filter(keep)
    cls = readout_class(
        rows["time_step"].to_numpy(),
        rows["length_of_study_time_step"].to_numpy(),
        rows["in_study_repair"].to_numpy(),
    )
    return (
        rows.with_columns(
            duration=(pl.col("length_of_study_time_step") - pl.col("time_step")).cast(pl.Float32),
            event=pl.col("in_study_repair").cast(pl.Int8),
            window_class=pl.Series(cls).cast(pl.Int8, strict=False),
            weight=(1.0 / pl.len().over("vehicle_id")).cast(pl.Float32),
        )
        .drop("length_of_study_time_step", "in_study_repair")
        .sort(KEY)
    )


def last_rows(features: pl.DataFrame, labels: pl.DataFrame) -> pl.DataFrame:
    """The cut point of validation and test vehicles: their last readout, with its class."""
    last = features.group_by("vehicle_id").agg(pl.col("time_step").max())
    return (
        features.join(last, on=KEY)
        .join(labels, on="vehicle_id")
        .rename({"class_label": "window_class"})
        .with_columns(pl.col("window_class").cast(pl.Int8))
        .sort("vehicle_id")
    )


def feature_names(frame: pl.DataFrame) -> list[str]:
    """Model inputs: every column except ids and targets."""
    targets = {"vehicle_id", "duration", "event", "window_class", "weight"}
    return [c for c in frame.columns if c not in targets]


def run(processed_dir: Path = PROCESSED) -> dict[str, object]:
    """Write features_{train,validation,test}.parquet."""
    summary = {}
    for split in ("train", "validation", "test"):
        readouts = pl.read_parquet(processed_dir / f"{split}_readouts.parquet")
        specs = pl.read_parquet(processed_dir / f"{split}_specs.parquet")
        if split in ("validation", "test"):
            last = readouts.group_by("vehicle_id").agg(pl.col("time_step").max())
            feats = add_specs(readout_features(readouts), specs).join(last, on=KEY, how="semi")
            table = last_rows(feats, pl.read_parquet(processed_dir / f"{split}_labels.parquet"))
        else:
            feats = add_specs(readout_features(readouts), specs)
            table = training_rows(feats, pl.read_parquet(processed_dir / "train_tte.parquet"))
        table = features_schema(feature_names(table)).validate(table)
        table.write_parquet(processed_dir / f"features_{split}.parquet")
        summary[split] = {
            "rows": table.height,
            "vehicles": table["vehicle_id"].n_unique(),
            "features": len(feature_names(table)),
        }
        log.info("features %s: %s", split, summary[split])
    return summary


def class_counts(table: pl.DataFrame) -> dict[int | None, int]:
    """Rows per window class (None: unknown)."""
    vc = table["window_class"].value_counts().sort("window_class")
    return dict(zip(vc["window_class"].to_list(), vc["count"].to_list(), strict=True))


def weighted_class_share(table: pl.DataFrame) -> dict[int, float]:
    """Class shares with the vehicle weights, over rows with a known class."""
    known = table.filter(pl.col("window_class").is_not_null())
    w = known.group_by("window_class").agg(pl.col("weight").sum()).sort("window_class")
    total = float(w["weight"].sum())
    return {int(c): float(s) / total for c, s in w.iter_rows()} if total else {}
