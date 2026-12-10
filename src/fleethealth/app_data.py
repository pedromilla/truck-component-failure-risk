"""Precomputed tables the app reads from data/app/ (versioned, under 5 MB). The app never trains.

- fleet: the test vehicles (a fleet the models never saw) at their last readout, with the
  calibrated Cox window probabilities, the expected saving of an inspection and the ranking;
- contributions: for each vehicle, its largest contributions to the Cox log hazard (and the rest);
- km: Kaplan-Meier curves of the fleet and of each specification category;
- metrics.json: headline figures from the reports and the published comparison numbers.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import polars as pl

from fleethealth import decision
from fleethealth.config import APP_DATA, MAX_VERSIONED_MB, PROCESSED, REPORTS

log = logging.getLogger(__name__)

FILES = ("fleet", "contributions", "km")
TOP_CONTRIBUTIONS = 10
# Test costs reported by Dimidov, Jafarnejad and Frank, "An Empirical Study on Predictive
# Maintenance for Component X in Heavy-Duty Scania Trucks", arXiv:2606.12486 (2026), Tables III
# and VII; the same 5,045 test vehicles and cost matrix. Not recomputed by this project.
LITERATURE = [
    {
        "source": "Dimidov et al. 2026, CatBoost (best on test)",
        "label_es": "Dimidov et al. 2026, CatBoost (el mejor en prueba)",
        "test_cost": 36724,
    },
    {
        "source": "Dimidov et al. 2026, XGBoost (chosen on validation)",
        "label_es": "Dimidov et al. 2026, XGBoost (elegido en validación)",
        "test_cost": 37733,
    },
    {
        "source": "Zhong and Wang 2024, Bi-LSTM (as cited by Dimidov et al.)",
        "label_es": "Zhong y Wang 2024, Bi-LSTM",
        "test_cost": 39123,
    },
    {
        "source": "Parton et al. 2024, GNN (as cited by Dimidov et al.)",
        "label_es": "Parton et al. 2024, red de grafos",
        "test_cost": 47612,
    },
    {
        "source": "Carpentier et al. 2024, XGBoost (as cited by Dimidov et al.)",
        "label_es": "Carpentier et al. 2024, XGBoost",
        "test_cost": 49671,
    },
]
LITERATURE_URL = "https://arxiv.org/abs/2606.12486"


def fleet_table(processed_dir: Path = PROCESSED) -> pl.DataFrame:
    """Test vehicles with probabilities, expected saving, suggested urgency and rank."""
    ids, y, probs = decision.load_probs("test", decision.MODEL, processed_dir)
    o = decision.options(probs)
    feats = pl.read_parquet(
        processed_dir / "features_test.parquet",
        columns=["vehicle_id", "time_step", "n_readouts", *[f"spec_{i}" for i in range(8)]],
    )
    fleet = pl.DataFrame(
        {
            "vehicle_id": ids,
            **{f"p{k}": probs[:, k].astype(np.float32) for k in range(5)},
            "saving": o["saving"].astype(np.float32),
            "alarm_class": o["alarm_class"].astype(np.int8),
            "inspect": o["saving"] > 0,
            "window_class": y.astype(np.int8),
        }
    ).join(feats, on="vehicle_id")
    order = np.argsort(-fleet["saving"].to_numpy(), kind="stable")
    rank = np.empty(len(order), dtype=np.int32)
    rank[order] = np.arange(1, len(order) + 1)
    return fleet.with_columns(rank=pl.Series(rank)).sort("rank")


def contribution_table(
    processed_dir: Path = PROCESSED, top: int = TOP_CONTRIBUTIONS
) -> pl.DataFrame:
    """Long table: each test vehicle's `top` largest Cox contributions and the sum of the rest."""
    wide = pl.read_parquet(processed_dir / "cox_contributions.parquet").filter(
        pl.col("split") == "test"
    )
    names = [c for c in wide.columns if c not in ("vehicle_id", "split")]
    long = wide.unpivot(index="vehicle_id", on=names, variable_name="feature", value_name="value")
    long = long.with_columns(
        rank=pl.col("value").abs().rank("ordinal", descending=True).over("vehicle_id")
    )
    kept = long.filter(pl.col("rank") <= top)
    rest = (
        long.filter(pl.col("rank") > top)
        .group_by("vehicle_id")
        .agg(pl.col("value").sum())
        .with_columns(feature=pl.lit("rest"), rank=pl.lit(top + 1, pl.UInt32))
    )
    return (
        pl.concat([kept, rest.select(kept.columns)])
        .with_columns(pl.col("value").cast(pl.Float32), pl.col("rank").cast(pl.Int16))
        .sort("vehicle_id", "rank")
    )


def km_table(processed_dir: Path = PROCESSED) -> pl.DataFrame:
    km = pl.read_parquet(processed_dir / "km_curves.parquet")
    return km.with_columns(pl.col("survival", "lower", "upper").cast(pl.Float32))


def app_metrics(reports_dir: Path = REPORTS) -> dict:
    read = lambda name: json.loads((reports_dir / name).read_text(encoding="utf-8"))  # noqa: E731
    surv, models, dec = read("survival.json"), read("models.json"), read("decision.json")
    return {
        "weibull": surv["weibull"],
        "logrank": surv["logrank"],
        "repairs": surv["repairs"],
        "vehicles_train": surv["vehicles"],
        "cv": models["cv"],
        "test": models["test"],
        "reference_test": models["reference_test"],
        "best": models["best_on_validation"],
        "decision": dec,
        "literature": LITERATURE,
        "literature_url": LITERATURE_URL,
    }


def run(processed_dir: Path = PROCESSED, reports_dir: Path = REPORTS, out_dir: Path = APP_DATA):
    """Write data/app/ and check that it stays under the versioning limit."""
    tables = {
        "fleet": fleet_table(processed_dir),
        "contributions": contribution_table(processed_dir),
        "km": km_table(processed_dir),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.parquet"):
        if old.stem not in FILES:
            old.unlink()  # the template's demo table
    sizes = {}
    for name, table in tables.items():
        path = out_dir / f"{name}.parquet"
        table.write_parquet(path, compression="zstd", compression_level=19)
        sizes[name] = path.stat().st_size
    (out_dir / "metrics.json").write_text(
        json.dumps(app_metrics(reports_dir), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    total = sum(p.stat().st_size for p in out_dir.iterdir()) / 1e6
    if total >= MAX_VERSIONED_MB:
        raise ValueError(f"data/app is {total:.1f} MB, over {MAX_VERSIONED_MB} MB")
    log.info("data/app: %.2f MB %s", total, sizes)
    return sizes
