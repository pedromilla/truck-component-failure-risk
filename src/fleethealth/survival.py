"""Survival analysis of Component X and the two baselines (step 5.3).

- Kaplan-Meier of time to repair for the fleet and by specification, with log-rank tests;
- a fleet Weibull (shape beta, scale eta): beta > 1 means wear-out, beta < 1 early failures;
- a landmark Cox PH: hazard of repair from a cut point, given the features at the cut;
- baselines for step 5.4: the fleet Weibull conditioned on age (no sensors) and a multinomial
  logistic regression on the features of the last readout.

Every model gives the probabilities of the five window classes at a cut point (class 4: repair
within 6 time units, 3: 6 to 12, 2: 12 to 24, 1: 24 to 48, 0: later or never). A vehicle is
assigned the class with the lowest expected challenge cost. Only validation is scored here;
test stays untouched until the final evaluation.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from fleethealth.config import PROCESSED, REPORTS, SEED
from fleethealth.costs import COST_MATRIX, challenge_cost
from fleethealth.ingest import COUNTERS, HISTOGRAMS, SPECS

log = logging.getLogger(__name__)

HORIZONS = (6.0, 12.0, 24.0, 48.0)  # upper edges of classes 4, 3, 2 and 1
KM_GRID = tuple(float(t) for t in range(0, 501, 5))
MIN_GROUP = 200  # vehicles needed for a specification category to get its own KM curve
REPORT_FILE = "survival.md"
METRICS_FILE = "survival.json"
PREDICTIONS_FILE = "predictions_validation_baselines.parquet"


@dataclass(frozen=True)
class SurvivalConfig:
    """Fixed before scoring validation."""

    cox_penalizer: float = 0.01
    logistic_c: float = 1.0
    min_category_share: float = 0.01  # rarer specification categories are pooled
    seed: int = SEED


CONFIG = SurvivalConfig()

COX_FEATURES = (
    "time_step",
    "n_readouts",
    *[f"{c}_rate" for c in COUNTERS],
    *[f"{c}_slope_w40" for c in COUNTERS],
    *[f"h{v}_{m}" for v in HISTOGRAMS for m in ("mean", "tail", "recent_mean")],
)


# ---------------------------------------------------------------- vehicle level


def vehicles(processed_dir: Path = PROCESSED) -> pl.DataFrame:
    """One row per training vehicle: duration, event (repair) and specifications."""
    tte = pl.read_parquet(processed_dir / "train_tte.parquet")
    specs = pl.read_parquet(processed_dir / "train_specs.parquet")
    return tte.join(specs, on="vehicle_id").rename(
        {"length_of_study_time_step": "duration", "in_study_repair": "event"}
    )


def km_curves(v: pl.DataFrame, grid=KM_GRID) -> pl.DataFrame:
    """Kaplan-Meier survival on a time grid: fleet, and per category of each specification."""
    from lifelines import KaplanMeierFitter

    rows = []

    def add(spec: str, category: str, part: pl.DataFrame) -> None:
        kmf = KaplanMeierFitter().fit(part["duration"].to_numpy(), part["event"].to_numpy())
        times = np.asarray(grid)
        surv = kmf.survival_function_at_times(times).to_numpy()
        ci = (
            kmf.confidence_interval_survival_function_.reindex(
                kmf.confidence_interval_survival_function_.index.union(times)
            )
            .ffill()
            .loc[times]
        )
        for t, s, lo, hi in zip(times, surv, ci.iloc[:, 0], ci.iloc[:, 1], strict=True):
            rows.append(
                {
                    "spec": spec,
                    "category": category,
                    "vehicles": part.height,
                    "repairs": int(part["event"].sum()),
                    "t": float(t),
                    "survival": float(s),
                    "lower": float(lo),
                    "upper": float(hi),
                }
            )

    add("fleet", "all", v)
    for spec in SPECS:
        for (category,), part in v.group_by(spec):
            if part.height >= MIN_GROUP:
                add(spec, category, part)
    return pl.DataFrame(rows)


def logrank_by_spec(v: pl.DataFrame) -> list[dict]:
    """Log-rank test of time to repair across the categories of each specification."""
    from lifelines.statistics import multivariate_logrank_test

    out = []
    for spec in SPECS:
        counts = v[spec].value_counts()
        keep = counts.filter(pl.col("count") >= MIN_GROUP)[spec]
        part = v.filter(pl.col(spec).is_in(keep.implode()))
        if keep.len() < 2:
            continue
        res = multivariate_logrank_test(
            part["duration"].to_numpy(), part[spec].to_numpy(), part["event"].to_numpy()
        )
        out.append(
            {
                "spec": spec,
                "categories": keep.len(),
                "vehicles": part.height,
                "chi2": float(res.test_statistic),
                "p_value": float(res.p_value),
            }
        )
    return sorted(out, key=lambda d: d["p_value"])


def fit_weibull(v: pl.DataFrame) -> dict:
    """Fleet Weibull of time to repair (censored at the end of the study)."""
    from lifelines import WeibullFitter

    wf = WeibullFitter().fit(v["duration"].to_numpy(), v["event"].to_numpy())
    s = wf.summary  # parameter estimates with 95 % intervals (rho_ = beta, lambda_ = eta)
    return {
        "beta": float(wf.rho_),
        "beta_lower": float(s.loc["rho_", "coef lower 95%"]),
        "beta_upper": float(s.loc["rho_", "coef upper 95%"]),
        "eta": float(wf.lambda_),
        "eta_lower": float(s.loc["lambda_", "coef lower 95%"]),
        "eta_upper": float(s.loc["lambda_", "coef upper 95%"]),
        "median_life": float(wf.median_survival_time_),
    }


# ---------------------------------------------------------------- window probabilities


def window_probs_from_cdf(cdf: np.ndarray) -> np.ndarray:
    """Class probabilities from F(h) at h = 6, 12, 24, 48 (columns), one row per cut point."""
    f6, f12, f24, f48 = (np.clip(cdf[:, i], 0, 1) for i in range(4))
    f12 = np.maximum(f12, f6)  # a CDF never decreases
    f24 = np.maximum(f24, f12)
    f48 = np.maximum(f48, f24)
    probs = np.column_stack([1 - f48, f48 - f24, f24 - f12, f12 - f6, f6])
    return np.clip(probs, 0, 1) / np.clip(probs, 0, 1).sum(axis=1, keepdims=True)


def weibull_window_probs(beta: float, eta: float, age: np.ndarray) -> np.ndarray:
    """Fleet Weibull conditioned on survival to the current age (no sensor information)."""
    age = np.asarray(age, dtype=float)[:, None]
    h = np.asarray(HORIZONS)[None, :]
    cdf = 1 - np.exp((age / eta) ** beta - ((age + h) / eta) ** beta)
    return window_probs_from_cdf(cdf)


def bayes_classes(probs: np.ndarray) -> np.ndarray:
    """The class with the lowest expected challenge cost for each row."""
    return (probs @ COST_MATRIX).argmin(axis=1)


# ---------------------------------------------------------------- design matrix


@dataclass
class Design:
    """Standardization and specification categories learned on training rows."""

    means: dict[str, float]
    stds: dict[str, float]
    categories: dict[str, list[str]]

    @classmethod
    def fit(cls, frame: pl.DataFrame, min_share: float) -> Design:
        x = frame.select(COX_FEATURES)
        means = {c: float(x[c].mean() or 0.0) for c in COX_FEATURES}
        stds = {c: float(x[c].std() or 1.0) or 1.0 for c in COX_FEATURES}
        cats = {}
        for spec in SPECS:
            share = (
                frame[spec.lower()].value_counts(normalize=True).sort("proportion", descending=True)
            )
            kept = share.filter(pl.col("proportion") >= min_share)[spec.lower()].to_list()
            cats[spec.lower()] = [str(c) for c in kept[1:]]  # the most common is the reference
        return cls(means, stds, cats)

    def transform(self, frame: pl.DataFrame) -> pd.DataFrame:
        cols = {}
        for c in COX_FEATURES:
            z = (frame[c].cast(pl.Float64).to_numpy() - self.means[c]) / self.stds[c]
            cols[c] = np.nan_to_num(np.clip(z, -10, 10), nan=0.0)  # missing -> training mean
        for spec, cats in self.categories.items():
            values = frame[spec].cast(pl.String).to_numpy()
            for cat in cats:
                cols[f"{spec}_cat{cat}"] = (values == cat).astype(float)
        return pd.DataFrame(cols)


# ---------------------------------------------------------------- models


def one_cut_per_vehicle(rows: pl.DataFrame, seed: int = SEED) -> pl.DataFrame:
    """One random cut point per vehicle (independent rows, weight 1)."""
    rank = pl.int_range(pl.len()).shuffle(seed=seed).over("vehicle_id")
    return rows.filter(rank == 0).with_columns(weight=pl.lit(1.0, pl.Float32))


def fit_cox(rows: pl.DataFrame, design: Design, cfg: SurvivalConfig = CONFIG):
    """Landmark Cox PH on cut points: hazard of repair from the cut, weighted by vehicle.

    Cut points of one vehicle are correlated, so the standard errors of this fit are too small;
    hazard ratios with valid intervals come from one cut per vehicle (see run). Clustered robust
    errors would be the alternative, but lifelines needs hours for them on 316,000 rows.
    """
    from lifelines import CoxPHFitter

    df = design.transform(rows)
    df["duration"] = rows["duration"].to_numpy().clip(min=1e-3)
    df["event"] = rows["event"].to_numpy()
    df["weight"] = rows["weight"].to_numpy()
    cph = CoxPHFitter(penalizer=cfg.cox_penalizer)
    cph.fit(df, "duration", "event", weights_col="weight")
    return cph


def cox_window_probs(cph, design: Design, frame: pl.DataFrame) -> np.ndarray:
    surv = cph.predict_survival_function(design.transform(frame), times=list(HORIZONS))
    return window_probs_from_cdf(1 - surv.to_numpy().T)


def fit_logistic(rows: pl.DataFrame, design: Design, cfg: SurvivalConfig = CONFIG):
    """Multinomial logistic regression of the window class on the features at the cut."""
    from sklearn.linear_model import LogisticRegression

    known = rows.filter(pl.col("window_class").is_not_null())
    model = LogisticRegression(C=cfg.logistic_c, max_iter=2_000)
    model.fit(
        design.transform(known).to_numpy(),
        known["window_class"].to_numpy(),
        sample_weight=known["weight"].to_numpy(),
    )
    return model


def evaluate(probs: np.ndarray, y: np.ndarray) -> dict:
    """Imminent-failure ranking (class >= 1) and the challenge cost of the Bayes decision."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    imminent = (y >= 1).astype(int)
    risk = 1 - probs[:, 0]
    pred = bayes_classes(probs)
    return {
        "auc_imminent": float(roc_auc_score(imminent, risk)),
        "ap_imminent": float(average_precision_score(imminent, risk)),
        "challenge_cost": challenge_cost(y, pred),
        "alarms": int((pred >= 1).sum()),
    }


def reference_costs(y: np.ndarray) -> dict:
    """Costs of constant decisions: never alarm, and always the most urgent class."""
    return {f"always_{m}": challenge_cost(y, np.full_like(y, m)) for m in range(5)}


def ph_check(cph, rows: pl.DataFrame, design: Design, cfg: SurvivalConfig = CONFIG) -> dict:
    """Schoenfeld-residual test of proportional hazards on the rows the model was fitted on."""
    from lifelines.statistics import proportional_hazard_test

    sample = rows
    df = design.transform(sample)
    df["duration"] = sample["duration"].to_numpy().clip(min=1e-3)
    df["event"] = sample["event"].to_numpy()
    df["weight"] = sample["weight"].to_numpy()
    res = proportional_hazard_test(cph, df, time_transform="rank")
    p = res.summary["p"]
    return {"covariates": len(p), "violations_p_lt_0_01": int((p < 0.01).sum())}


def report(m: dict) -> str:
    """Markdown summary for reports/survival.md."""
    w = m["weibull"]
    lines = [
        "# Survival analysis and baselines (step 5.3)",
        "",
        "Generated by `make train` (`src/fleethealth/survival.py`). Time is in the dataset's "
        "anonymized time units; values were perturbed by the data owners.",
        "",
        "## Fleet",
        "",
        f"- Training vehicles: {m['vehicles']:,}; repairs of Component X: {m['repairs']:,} "
        f"({m['repairs'] / m['vehicles']:.1%}); the rest are censored at the end of the study.",
        f"- Weibull of time to repair: shape beta = {w['beta']:.2f} "
        f"(95 % CI {w['beta_lower']:.2f}-{w['beta_upper']:.2f}), scale eta = {w['eta']:,.0f} "
        f"({w['eta_lower']:,.0f}-{w['eta_upper']:,.0f}); "
        + (
            "wear-out (beta > 1)."
            if w["beta_lower"] > 1
            else "early failures (beta < 1)."
            if w["beta_upper"] < 1
            else "no clear trend."
        ),
        "",
        "## Specifications (log-rank test, categories with 200+ vehicles)",
        "",
        "| Specification | Categories | Vehicles | Chi-square | p-value |",
        "|---|--:|--:|--:|--:|",
        *[
            f"| {r['spec']} | {r['categories']} | {r['vehicles']:,} | {r['chi2']:.1f} | "
            f"{r['p_value']:.2g} |"
            for r in m["logrank"]
        ],
        "",
        "## Landmark Cox PH",
        "",
        f"Concordance on training cut points: {m['cox']['concordance']:.3f}. Proportional "
        f"hazards: {m['cox']['ph']['violations_p_lt_0_01']} of {m['cox']['ph']['covariates']} "
        "covariates reject it at p < 0.01 (Schoenfeld test), so hazard ratios are "
        "averages over time. Hazard ratios and intervals come from one random cut per vehicle "
        "(independent rows); predictions use every weighted cut point.",
        "",
        "Ten covariates with the largest |z| (per standard deviation; specification categories "
        "against the most common one):",
        "",
        "| Covariate (standardized) | Hazard ratio | 95 % CI |",
        "|---|--:|--:|",
        *[
            f"| `{r['covariate']}` | {r['hr']:.2f} | {r['lower']:.2f}-{r['upper']:.2f} |"
            for r in m["cox"]["top"]
        ],
        "",
        "Variables are anonymized, so these are patterns, not causes. Age and readouts so far "
        "lower the hazard *from the cut* even though the fleet Weibull shows wear-out: usage "
        "counters already carry part of the wear, and time is measured from the cut point.",
        "",
        f"## Validation ({m['validation']['vehicles']:,} vehicles at their last readout)",
        "",
        "Each vehicle gets the class with the lowest expected challenge cost.",
        "",
        "| Model | AUC imminent (class >= 1) | AP imminent | Challenge cost | Alarms |",
        "|---|--:|--:|--:|--:|",
        *[
            f"| {name} | {r['auc_imminent']:.3f} | {r['ap_imminent']:.3f} | "
            f"{r['challenge_cost']:,} | {r['alarms']:,} |"
            for name, r in m["validation"]["models"].items()
        ],
        "",
        "Constant decisions: "
        + ", ".join(
            f"always class {k[-1]} = {v:,}" for k, v in m["validation"]["reference"].items()
        )
        + ".",
        "",
    ]
    return "\n".join(lines)


def run(processed_dir: Path = PROCESSED, reports_dir: Path = REPORTS, cfg=CONFIG) -> dict:
    """Fit everything on training data and score the validation vehicles."""
    v = vehicles(processed_dir)
    km = km_curves(v)
    logrank = logrank_by_spec(v)
    weibull = fit_weibull(v)
    rows = pl.read_parquet(processed_dir / "features_train.parquet")
    val = pl.read_parquet(processed_dir / "features_validation.parquet")
    design = Design.fit(rows, cfg.min_category_share)
    cph = fit_cox(rows, design, cfg)
    logit = fit_logistic(rows, design, cfg)
    y = val["window_class"].to_numpy().astype(int)
    probs = {
        "Fleet Weibull (age only)": weibull_window_probs(
            weibull["beta"], weibull["eta"], val["time_step"].to_numpy()
        ),
        "Logistic on the last readout": logit.predict_proba(design.transform(val).to_numpy()),
        "Landmark Cox PH": cox_window_probs(cph, design, val),
    }
    inference_rows = one_cut_per_vehicle(rows, cfg.seed)
    inference = fit_cox(inference_rows, design, cfg)
    summary = inference.summary
    top = summary.reindex(summary["z"].abs().sort_values(ascending=False).index).head(10)
    metrics = {
        "config": asdict(cfg),
        "vehicles": v.height,
        "repairs": int(v["event"].sum()),
        "weibull": weibull,
        "logrank": logrank,
        "cox": {
            "concordance": float(cph.concordance_index_),
            "ph": ph_check(inference, inference_rows, design, cfg),
            "top": [
                {
                    "covariate": str(i),
                    "hr": float(r["exp(coef)"]),
                    "lower": float(r["exp(coef) lower 95%"]),
                    "upper": float(r["exp(coef) upper 95%"]),
                }
                for i, r in top.iterrows()
            ],
        },
        "validation": {
            "vehicles": len(y),
            "models": {name: evaluate(p, y) for name, p in probs.items()},
            "reference": reference_costs(y),
        },
    }
    km.write_parquet(processed_dir / "km_curves.parquet")
    preds = pl.DataFrame({"vehicle_id": val["vehicle_id"], "window_class": val["window_class"]})
    for name, key in (
        ("Fleet Weibull (age only)", "weibull"),
        ("Logistic on the last readout", "logistic"),
        ("Landmark Cox PH", "cox"),
    ):
        preds = preds.with_columns(
            [pl.Series(f"{key}_p{k}", probs[name][:, k].astype(np.float32)) for k in range(5)]
        )
    preds.write_parquet(processed_dir / PREDICTIONS_FILE)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / REPORT_FILE).write_text(report(metrics), encoding="utf-8", newline="\n")
    (reports_dir / METRICS_FILE).write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    log.info("validation: %s", metrics["validation"]["models"])
    return metrics
