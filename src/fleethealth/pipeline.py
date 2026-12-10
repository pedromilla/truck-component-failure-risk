"""Pipeline stages run by `python -m fleethealth <stage>` (see the Makefile)."""

from __future__ import annotations

import logging

from fleethealth import ingest

log = logging.getLogger(__name__)


def run_data() -> dict[str, object]:
    """Download SCANIA Component X (pinned SHA-256) and write the processed tables (5.1)."""
    return ingest.run()


def run_features() -> dict[str, object]:
    """Per-vehicle features at cut points, from readouts up to the cut only (step 5.2)."""
    from fleethealth import features

    return features.run()


def run_train() -> dict[str, object]:
    """Survival analysis and baselines (step 5.3)."""
    from fleethealth import survival

    return survival.run()


def run_evaluate() -> dict[str, object]:
    """Models with GroupKFold, calibration and the final test (5.4), then the decision (5.5)."""
    from fleethealth import app_data, decision, docs, models

    metrics = models.run()
    metrics["decision"] = decision.run()
    app_data.run()
    docs.run()
    return metrics
