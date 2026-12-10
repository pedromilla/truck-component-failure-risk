"""Data contracts (pandera) for the project tables."""

from __future__ import annotations

import pandera.pandas as pa
import pandera.polars as pap
import polars as pl

DEMO_SCHEMA = pa.DataFrameSchema(
    {
        "asset_id": pa.Column(str, pa.Check.str_matches(r"^A\d{2}$")),
        "period": pa.Column("datetime64[ns]"),
        "value": pa.Column(float, pa.Check.ge(0)),
    },
    unique=["asset_id", "period"],
    strict=True,
    coerce=True,
)


# ---------------------------------------------------------------- SCANIA Component X (Polars)

_VEHICLE = pap.Column(pl.Int32, pap.Check.ge(0), unique=True)

SPECS_SCHEMA = pap.DataFrameSchema(
    {
        "vehicle_id": _VEHICLE,
        **{
            f"Spec_{i}": pap.Column(pl.String, pap.Check.str_matches(r"^Cat\d+$")) for i in range(8)
        },
    },
    strict=True,
    ordered=True,
)

TTE_SCHEMA = pap.DataFrameSchema(
    {
        "vehicle_id": _VEHICLE,
        "length_of_study_time_step": pap.Column(pl.Float64, pap.Check.gt(0)),
        "in_study_repair": pap.Column(pl.Int64, pap.Check.isin([0, 1])),
    },
    strict=True,
    ordered=True,
)

LABELS_SCHEMA = pap.DataFrameSchema(
    {
        "vehicle_id": _VEHICLE,
        "class_label": pap.Column(pl.Int64, pap.Check.isin([0, 1, 2, 3, 4])),
    },
    strict=True,
    ordered=True,
)


def readouts_schema(features: list[str]) -> pap.DataFrameSchema:
    """Readouts: one row per vehicle and time step; operational variables may be missing."""
    return pap.DataFrameSchema(
        {
            "vehicle_id": pap.Column(pl.Int32, pap.Check.ge(0)),
            "time_step": pap.Column(pl.Float64, pap.Check.ge(0)),
            **{f: pap.Column(pl.Float64, nullable=True) for f in features},
        },
        unique=["vehicle_id", "time_step"],
        strict=True,
        ordered=True,
    )


def features_schema(names: list[str]) -> pap.DataFrameSchema:
    """Model table: one row per cut point; targets valid; no infinite feature values."""
    finite = pap.Check(lambda data: data.lazyframe.select(pl.col(data.key).is_infinite().not_()))
    cols = {
        "vehicle_id": pap.Column(pl.Int32, pap.Check.ge(0)),
        "time_step": pap.Column(pl.Float64, pap.Check.ge(0)),
        "window_class": pap.Column(pl.Int8, pap.Check.isin([0, 1, 2, 3, 4]), nullable=True),
    }
    for name in names:
        if name not in cols:
            cols[name] = pap.Column(
                None, [finite] if not name.startswith("spec_") else [], nullable=True
            )
    return pap.DataFrameSchema(cols, unique=["vehicle_id", "time_step"])
