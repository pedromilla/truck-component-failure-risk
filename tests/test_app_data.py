"""The versioned app tables: size, consistency with the reports and the decision rule."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from fleethealth import app_data, decision
from fleethealth.config import MAX_VERSIONED_MB

DATA = Path(__file__).resolve().parents[1] / "data" / "app"


def test_app_files_exist_and_stay_small() -> None:
    assert {p.stem for p in DATA.glob("*.parquet")} == set(app_data.FILES)
    assert sum(p.stat().st_size for p in DATA.iterdir()) / 1e6 < MAX_VERSIONED_MB


def test_fleet_probabilities_and_ranking() -> None:
    fleet = pl.read_parquet(DATA / "fleet.parquet")
    p = fleet.select([f"p{k}" for k in range(5)]).to_numpy().astype(float)
    assert np.allclose(p.sum(axis=1), 1, atol=1e-5) and (p >= 0).all()
    assert fleet["rank"].to_list() == list(range(1, fleet.height + 1))
    assert fleet["saving"].is_sorted(descending=True)
    assert fleet["vehicle_id"].n_unique() == fleet.height


def test_bayes_decision_reproduces_the_reported_test_cost() -> None:
    fleet = pl.read_parquet(DATA / "fleet.parquet")
    p = fleet.select([f"p{k}" for k in range(5)]).to_numpy().astype(float)
    p /= p.sum(axis=1, keepdims=True)
    y = fleet["window_class"].to_numpy().astype(int)
    m = json.loads((DATA / "metrics.json").read_text(encoding="utf-8"))
    path = decision.capacity_path(p, y)
    assert path["realized"][-1] == m["test"]["cox"]["challenge_cost"]


def test_contributions_cover_every_vehicle() -> None:
    c = pl.read_parquet(DATA / "contributions.parquet")
    fleet = pl.read_parquet(DATA / "fleet.parquet")
    per = c.group_by("vehicle_id").len()
    assert per.height == fleet.height and (per["len"] == app_data.TOP_CONTRIBUTIONS + 1).all()
