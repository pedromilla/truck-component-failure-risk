"""Pipeline stages. Replace the demo stages with the project's real ones."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from fleethealth import ingest
from fleethealth.config import APP_DATA, SEED
from fleethealth.schemas import DEMO_SCHEMA

log = logging.getLogger(__name__)
APP_FILE = "demo.parquet"


def make_demo_data(n_assets: int = 3, n_periods: int = 24, seed: int = SEED) -> pd.DataFrame:
    """Build a seeded demo table: one non-negative monthly value per asset."""
    rng = np.random.default_rng(seed)
    periods = pd.date_range("2024-01-01", periods=n_periods, freq="MS")
    frames = []
    for i in range(n_assets):
        level, slope = rng.uniform(20, 60), rng.normal(0, 0.5)
        values = level + slope * np.arange(n_periods) + rng.normal(0, 4, n_periods)
        frames.append(
            pd.DataFrame(
                {
                    "asset_id": f"A{i + 1:02d}",
                    "period": periods,
                    "value": np.clip(values, 0, None).round(2),
                }
            )
        )
    return DEMO_SCHEMA.validate(pd.concat(frames, ignore_index=True))


def load_app_data(path: Path | None = None) -> pd.DataFrame:
    """Read the precomputed app table and validate its contract."""
    return DEMO_SCHEMA.validate(pd.read_parquet(path or APP_DATA / APP_FILE))


def write_demo_app_data() -> Path:
    """Write the template demo table read by the placeholder app (replaced in step 5.6)."""
    df = make_demo_data()
    APP_DATA.mkdir(parents=True, exist_ok=True)
    out = APP_DATA / APP_FILE
    df.to_parquet(out, index=False)
    log.info("wrote %s shape=%s", out.name, df.shape)
    return out


def run_data() -> dict[str, object]:
    """Download SCANIA Component X (pinned SHA-256) and write the processed tables (5.1)."""
    return ingest.run()


def _not_implemented(stage: str) -> None:
    """Log that a stage still has to be implemented in the project."""
    log.warning("stage '%s' is not implemented in the template", stage)


def run_features() -> dict[str, object]:
    """Per-vehicle features at cut points, from readouts up to the cut only (step 5.2)."""
    from fleethealth import features

    return features.run()


def run_train() -> dict[str, object]:
    """Survival analysis and baselines (step 5.3)."""
    from fleethealth import survival

    return survival.run()


def run_evaluate() -> None:
    """Evaluate models against the baseline and write app artifacts."""
    _not_implemented("evaluate")
