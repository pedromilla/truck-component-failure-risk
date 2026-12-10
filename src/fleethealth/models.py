"""Risk models of Component X, cross-validated by vehicle, calibrated and tested once (step 5.4).

Models (fixed settings, no tuning on validation or test):
- LightGBM multiclass on the window class of each cut point;
- XGBoost survival:aft (normal errors) on the time from the cut to the repair;
- Random Survival Forest (scikit-survival) on a weighted sample of cut points (it does not scale
  to all 316,000);
- the landmark Cox PH and the two baselines of step 5.3 (fleet Weibull, logistic regression).

Every model yields the five window-class probabilities and survival at 6, 12, 24 and 48 time
units. Evaluation:
1. GroupKFold by vehicle on training cut points: Uno's C (truncated at 48), integrated Brier
   score and time-dependent AUC on one cut per vehicle, and the weighted challenge cost.
2. Validation: each model's class priors are re-estimated (prior shift: one bias per class on the
   log-probabilities), because validation and test cut vehicles closer to the failure than a
   uniform cut. Validation costs are in-sample for this step.
3. Test: scored once, with the calibrated models; the challenge's own metric.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl

from fleethealth import survival as surv
from fleethealth.config import PROCESSED, REPORTS, SEED
from fleethealth.costs import COST_MATRIX, challenge_cost
from fleethealth.features import feature_names

log = logging.getLogger(__name__)

TIMES = surv.HORIZONS  # 6, 12, 24, 48
MODELS = ("lightgbm", "xgboost_aft", "rsf", "cox", "logistic", "weibull")
LABEL = {
    "lightgbm": "LightGBM multiclass (windows)",
    "xgboost_aft": "XGBoost survival:aft",
    "rsf": "Random Survival Forest",
    "cox": "Landmark Cox PH",
    "logistic": "Baseline: logistic on the last readout",
    "weibull": "Baseline: fleet Weibull (age only)",
}


@dataclass(frozen=True)
class ModelConfig:
    """Fixed before the first run."""

    folds: int = 5
    lgbm_rounds: int = 400
    lgbm_learning_rate: float = 0.05
    lgbm_leaves: int = 31
    xgb_rounds: int = 400
    xgb_depth: int = 6
    xgb_sigma: float = 1.2
    rsf_rows: int = 8_000
    rsf_trees: int = 100
    rsf_leaf: int = 30
    seed: int = SEED


CONFIG = ModelConfig()


# ---------------------------------------------------------------- helpers


def probs_from_survival(s: np.ndarray) -> np.ndarray:
    """Window-class probabilities from survival at 6, 12, 24, 48 (columns)."""
    return surv.window_probs_from_cdf(1 - s)


def survival_from_probs(p: np.ndarray) -> np.ndarray:
    """Survival at 6, 12, 24, 48 from window-class probabilities."""
    return np.column_stack([1 - p[:, 4], 1 - p[:, 4] - p[:, 3], p[:, 0] + p[:, 1], p[:, 0]])


def structured(event: np.ndarray, duration: np.ndarray):
    from sksurv.util import Surv

    return Surv.from_arrays(event.astype(bool), np.clip(duration, 1e-3, None))


# ---------------------------------------------------------------- models


class LightGBMWindows:
    """Multiclass LightGBM on cut points with a known window class, weighted by vehicle."""

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg

    def fit(self, rows: pl.DataFrame) -> LightGBMWindows:
        import lightgbm as lgb

        known = rows.filter(pl.col("window_class").is_not_null())
        self.names = feature_names(rows)
        data = lgb.Dataset(
            known.select(self.names).to_numpy(),
            known["window_class"].to_numpy(),
            weight=known["weight"].to_numpy(),
            feature_name=self.names,
            free_raw_data=True,
        )
        params = {
            "objective": "multiclass",
            "num_class": 5,
            "learning_rate": self.cfg.lgbm_learning_rate,
            "num_leaves": self.cfg.lgbm_leaves,
            "min_child_samples": 100,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "seed": self.cfg.seed,
            "verbose": -1,
            "num_threads": 4,
        }
        self.booster = lgb.train(params, data, num_boost_round=self.cfg.lgbm_rounds)
        return self

    def window_probs(self, frame: pl.DataFrame) -> np.ndarray:
        return self.booster.predict(frame.select(self.names).to_numpy())

    def contributions(self, frame: pl.DataFrame) -> np.ndarray:
        """TreeSHAP contributions to f4 - f0: log-odds of failing within 6 units vs later."""
        raw = self.booster.predict(frame.select(self.names).to_numpy(), pred_contrib=True)
        k = len(self.names) + 1
        return raw[:, 4 * k : 5 * k] - raw[:, 0:k]


class XGBoostAFT:
    """Accelerated failure time with normal errors on log time from the cut."""

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg

    def fit(self, rows: pl.DataFrame) -> XGBoostAFT:
        import xgboost as xgb

        self.names = feature_names(rows)
        dur = rows["duration"].to_numpy().clip(min=1e-3)
        upper = np.where(rows["event"].to_numpy() == 1, dur, np.inf)
        data = xgb.DMatrix(
            rows.select(self.names).to_numpy(),
            weight=rows["weight"].to_numpy(),
            feature_names=self.names,
        )
        data.set_float_info("label_lower_bound", dur)
        data.set_float_info("label_upper_bound", upper)
        params = {
            "objective": "survival:aft",
            "eval_metric": "aft-nloglik",
            "aft_loss_distribution": "normal",
            "aft_loss_distribution_scale": self.cfg.xgb_sigma,
            "eta": 0.05,
            "max_depth": self.cfg.xgb_depth,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "seed": self.cfg.seed,
            "nthread": 4,
        }
        self.booster = xgb.train(params, data, num_boost_round=self.cfg.xgb_rounds)
        return self

    def _median_time(self, frame: pl.DataFrame) -> np.ndarray:
        import xgboost as xgb

        return self.booster.predict(
            xgb.DMatrix(frame.select(self.names).to_numpy(), feature_names=self.names)
        )

    def survival_at(self, frame: pl.DataFrame) -> np.ndarray:
        from scipy.stats import norm

        mu = np.log(np.clip(self._median_time(frame), 1e-6, None))[:, None]
        z = (np.log(np.asarray(TIMES))[None, :] - mu) / self.cfg.xgb_sigma
        return 1 - norm.cdf(z)

    def window_probs(self, frame: pl.DataFrame) -> np.ndarray:
        return probs_from_survival(self.survival_at(frame))


class RSF:
    """Random Survival Forest on a sample of cut points drawn in proportion to their weight."""

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg

    def fit(self, rows: pl.DataFrame) -> RSF:
        from sksurv.ensemble import RandomSurvivalForest

        self.names = feature_names(rows)
        rng = np.random.default_rng(self.cfg.seed)
        w = rows["weight"].to_numpy().astype(float)
        n = min(self.cfg.rsf_rows, rows.height)
        idx = rng.choice(rows.height, size=n, replace=False, p=w / w.sum())
        sample = rows[np.sort(idx)]
        self.model = RandomSurvivalForest(
            n_estimators=self.cfg.rsf_trees,
            min_samples_leaf=self.cfg.rsf_leaf,
            max_features="sqrt",
            n_jobs=4,
            random_state=self.cfg.seed,
            low_memory=False,
        )
        self.model.fit(
            sample.select(self.names).to_numpy(),
            structured(sample["event"].to_numpy(), sample["duration"].to_numpy()),
        )
        return self

    def survival_at(self, frame: pl.DataFrame) -> np.ndarray:
        fns = self.model.predict_survival_function(frame.select(self.names).to_numpy())
        times = np.clip(np.asarray(TIMES), fns[0].x.min(), fns[0].x.max())
        return np.vstack([fn(times) for fn in fns])

    def window_probs(self, frame: pl.DataFrame) -> np.ndarray:
        return probs_from_survival(self.survival_at(frame))


class CoxLandmark:
    """The landmark Cox model of step 5.3 behind the common interface."""

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg

    def fit(self, rows: pl.DataFrame) -> CoxLandmark:
        self.design = surv.Design.fit(rows, surv.CONFIG.min_category_share)
        self.cph = surv.fit_cox(rows, self.design)
        return self

    def window_probs(self, frame: pl.DataFrame) -> np.ndarray:
        return surv.cox_window_probs(self.cph, self.design, frame)


class LogisticBaseline:
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg

    def fit(self, rows: pl.DataFrame) -> LogisticBaseline:
        self.design = surv.Design.fit(rows, surv.CONFIG.min_category_share)
        self.model = surv.fit_logistic(rows, self.design)
        return self

    def window_probs(self, frame: pl.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self.design.transform(frame).to_numpy())


class WeibullBaseline:
    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg

    def fit(self, rows: pl.DataFrame) -> WeibullBaseline:
        """Fleet Weibull of the vehicles in `rows` only (no leak across folds)."""
        vehicles = rows.group_by("vehicle_id").agg(
            duration=(pl.col("time_step") + pl.col("duration")).first(),
            event=pl.col("event").first(),
        )
        self.params = surv.fit_weibull(vehicles)
        return self

    def window_probs(self, frame: pl.DataFrame) -> np.ndarray:
        return surv.weibull_window_probs(
            self.params["beta"], self.params["eta"], frame["time_step"].to_numpy()
        )


FACTORY = {
    "lightgbm": LightGBMWindows,
    "xgboost_aft": XGBoostAFT,
    "rsf": RSF,
    "cox": CoxLandmark,
    "logistic": LogisticBaseline,
    "weibull": WeibullBaseline,
}


# ---------------------------------------------------------------- metrics


def survival_metrics(train_one: pl.DataFrame, test_one: pl.DataFrame, probs: np.ndarray) -> dict:
    """Uno's C (tau = 48), integrated Brier score on 6-48 and mean time-dependent AUC."""
    from sksurv.metrics import (
        concordance_index_ipcw,
        cumulative_dynamic_auc,
        integrated_brier_score,
    )

    y_train = structured(train_one["event"].to_numpy(), train_one["duration"].to_numpy())
    y_test = structured(test_one["event"].to_numpy(), test_one["duration"].to_numpy())
    s = survival_from_probs(probs)
    risk = 1 - s[:, 3]
    c = concordance_index_ipcw(y_train, y_test, risk, tau=TIMES[-1])[0]
    ibs = integrated_brier_score(y_train, y_test, s, np.asarray(TIMES))
    _, auc = cumulative_dynamic_auc(y_train, y_test, 1 - s, np.asarray(TIMES))
    return {"uno_c": float(c), "ibs": float(ibs), "td_auc": float(auc)}


def weighted_cost(y: np.ndarray, probs: np.ndarray, w: np.ndarray) -> float:
    """Challenge cost per vehicle on weighted cut points (each vehicle weighs 1)."""
    pred = surv.bayes_classes(probs)
    return float((COST_MATRIX[y, pred] * w).sum() / w.sum())


# ---------------------------------------------------------------- calibration


def fit_prior_shift(probs: np.ndarray, y: np.ndarray) -> np.ndarray:
    """One bias per class added to log-probabilities, by maximum likelihood (class 0 fixed)."""
    from scipy.optimize import minimize

    logp = np.log(np.clip(probs, 1e-9, 1))

    def nll(b4: np.ndarray) -> float:
        b = np.concatenate([[0.0], b4])
        z = logp + b
        z -= z.max(axis=1, keepdims=True)
        log_norm = np.log(np.exp(z).sum(axis=1))
        return float(-(z[np.arange(len(y)), y] - log_norm).sum())

    res = minimize(nll, np.zeros(4), method="L-BFGS-B")
    return np.concatenate([[0.0], res.x])


def apply_prior_shift(probs: np.ndarray, bias: np.ndarray) -> np.ndarray:
    z = np.log(np.clip(probs, 1e-9, 1)) + bias
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def calibration_error(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error of P(class >= 1) over equal-count bins."""
    risk = 1 - probs[:, 0]
    hit = (y >= 1).astype(float)
    order = np.argsort(risk)
    err = 0.0
    for chunk in np.array_split(order, bins):
        err += len(chunk) * abs(risk[chunk].mean() - hit[chunk].mean())
    return float(err / len(y))


def decision_metrics(probs: np.ndarray, y: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    pred = surv.bayes_classes(probs)
    risk = 1 - probs[:, 0]
    imminent = (y >= 1).astype(int)
    return {
        "challenge_cost": challenge_cost(y, pred),
        "alarms": int((pred >= 1).sum()),
        "auc_imminent": float(roc_auc_score(imminent, risk)),
        "ap_imminent": float(average_precision_score(imminent, risk)),
        "ece_imminent": calibration_error(probs, y),
    }


# ---------------------------------------------------------------- pipeline


def cross_validate(rows: pl.DataFrame, names: tuple[str, ...], cfg: ModelConfig) -> dict:
    """GroupKFold by vehicle: out-of-fold probabilities for every model."""
    from sklearn.model_selection import GroupKFold

    oof = {m: np.zeros((rows.height, 5)) for m in names}
    groups = rows["vehicle_id"].to_numpy()
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=cfg.folds).split(groups, groups=groups)):
        train, test = rows[tr], rows[te]
        for m in names:
            oof[m][te] = FACTORY[m](cfg).fit(train).window_probs(test)
            log.info("fold %d %s done", fold + 1, m)
    return oof


def evaluate_oof(rows: pl.DataFrame, oof: dict) -> dict:
    """Survival metrics on one held-out cut per vehicle; weighted cost on known classes."""
    one_idx = (
        rows.with_row_index("i")
        .filter(pl.int_range(pl.len()).shuffle(seed=SEED).over("vehicle_id") == 0)["i"]
        .to_numpy()
    )
    one = rows[one_idx]
    known = rows["window_class"].is_not_null().to_numpy()
    y = rows["window_class"].to_numpy()[known].astype(int)
    w = rows["weight"].to_numpy()[known]
    out = {}
    for m, p in oof.items():
        out[m] = survival_metrics(one, one, p[one_idx]) | {
            "cost_per_vehicle": weighted_cost(y, p[known], w)
        }
    return out


def run(processed_dir: Path = PROCESSED, reports_dir: Path = REPORTS, cfg=CONFIG) -> dict:
    """Cross-validate, refit on all training cut points, calibrate on validation, score test."""
    rows = pl.read_parquet(processed_dir / "features_train.parquet")
    val = pl.read_parquet(processed_dir / "features_validation.parquet")
    test = pl.read_parquet(processed_dir / "features_test.parquet")
    oof = cross_validate(rows, MODELS, cfg)
    cv = evaluate_oof(rows, oof)
    y_val = val["window_class"].to_numpy().astype(int)
    y_test = test["window_class"].to_numpy().astype(int)
    fitted, val_raw, val_cal, test_cal, biases = {}, {}, {}, {}, {}
    out_val, out_test = (
        val.select("vehicle_id", "window_class"),
        test.select("vehicle_id", "window_class"),
    )
    for m in MODELS:
        model = FACTORY[m](cfg).fit(rows)
        fitted[m] = model
        pv, pt = model.window_probs(val), model.window_probs(test)
        biases[m] = fit_prior_shift(pv, y_val)
        cv_p, ct_p = apply_prior_shift(pv, biases[m]), apply_prior_shift(pt, biases[m])
        val_raw[m], val_cal[m], test_cal[m] = (
            decision_metrics(pv, y_val),
            decision_metrics(cv_p, y_val),
            decision_metrics(ct_p, y_test),
        )
        out_val = out_val.with_columns(
            [pl.Series(f"{m}_p{k}", cv_p[:, k].astype(np.float32)) for k in range(5)]
        )
        out_test = out_test.with_columns(
            [pl.Series(f"{m}_p{k}", ct_p[:, k].astype(np.float32)) for k in range(5)]
        )
        log.info("%s test cost %s", m, test_cal[m]["challenge_cost"])
    best = min(
        ("lightgbm", "xgboost_aft", "rsf", "cox"), key=lambda m: val_cal[m]["challenge_cost"]
    )
    metrics = {
        "config": asdict(cfg),
        "rows": rows.height,
        "vehicles": rows["vehicle_id"].n_unique(),
        "cv": cv,
        "validation_raw": val_raw,
        "validation_calibrated": val_cal,
        "test": test_cal,
        "prior_shift": {m: [float(x) for x in b] for m, b in biases.items()},
        "best_on_validation": best,
        "reference_test": surv.reference_costs(y_test),
    }
    out_val.write_parquet(processed_dir / "predictions_validation.parquet")
    out_test.write_parquet(processed_dir / "predictions_test.parquet")
    metrics["shap"] = shap_outputs(fitted["lightgbm"], val, test, processed_dir)
    metrics["cox_contributions"] = explain_cox(rows, val, test, processed_dir)
    metrics["label_convention"] = label_convention_check(rows, val, cfg)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "models.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (reports_dir / "models.md").write_text(report(metrics), encoding="utf-8", newline="\n")
    return metrics


def explain_cox(rows: pl.DataFrame, val: pl.DataFrame, test: pl.DataFrame, out_dir: Path) -> list:
    """Per-vehicle contributions of the Cox model (val + test) and their mean |value|.

    For a linear log-hazard the SHAP value of a feature is coefficient x (value - training mean),
    exactly: here the design is standardized with training means, so it is coefficient x z.
    """
    cox = CoxLandmark(CONFIG).fit(rows)
    coefs = cox.cph.params_
    frames = []
    for split, frame in (("validation", val), ("test", test)):
        z = cox.design.transform(frame)[coefs.index]
        contrib = z.to_numpy() * coefs.to_numpy()[None, :]
        frames.append(
            pl.DataFrame(contrib.astype(np.float32), schema=list(coefs.index)).with_columns(
                vehicle_id=frame["vehicle_id"], split=pl.lit(split)
            )
        )
    table = pl.concat(frames)
    table.write_parquet(out_dir / "cox_contributions.parquet")
    val_only = table.filter(pl.col("split") == "validation").select(list(coefs.index))
    imp = sorted(((n, float(val_only[n].abs().mean())) for n in coefs.index), key=lambda t: -t[1])
    return [{"feature": n, "mean_abs_contribution": v} for n, v in imp[:15]]


def label_convention_check(rows: pl.DataFrame, val: pl.DataFrame, cfg: ModelConfig) -> dict:
    """Post-hoc, validation only: censored readouts near the end as class 0 (the challenge's
    definition: no failure) instead of unknown, for the two classifiers."""
    y = val["window_class"].to_numpy().astype(int)
    out = {}
    for name, train in (
        ("unknown", rows),
        ("class_0", rows.with_columns(pl.col("window_class").fill_null(0))),
    ):
        for m in ("lightgbm", "logistic"):
            p = FACTORY[m](cfg).fit(train).window_probs(val)
            out[f"{m}_{name}"] = decision_metrics(p, y)
    return out


def shap_outputs(
    model: LightGBMWindows, val: pl.DataFrame, test: pl.DataFrame, out_dir: Path
) -> list:
    """Global mean |SHAP| (validation) and per-vehicle contributions for the app (val + test)."""
    frames = []
    for split, frame in (("validation", val), ("test", test)):
        contrib = model.contributions(frame)
        frames.append(
            pl.DataFrame(contrib[:, :-1].astype(np.float32), schema=model.names).with_columns(
                vehicle_id=frame["vehicle_id"],
                split=pl.lit(split),
                base=pl.Series(contrib[:, -1].astype(np.float32)),
            )
        )
    shap = pl.concat(frames)
    shap.write_parquet(out_dir / "shap_lightgbm.parquet")
    val_only = shap.filter(pl.col("split") == "validation").select(model.names)
    imp = sorted(((n, float(val_only[n].abs().mean())) for n in model.names), key=lambda t: -t[1])
    return [{"feature": n, "mean_abs_shap": v} for n, v in imp[:15]]


def report(m: dict) -> str:
    """Markdown summary for reports/models.md."""
    lines = [
        "# Models (step 5.4)",
        "",
        "Generated by `make evaluate` (`src/fleethealth/models.py`). Settings fixed before the "
        f"first run; {m['config']['folds']}-fold GroupKFold by vehicle on {m['rows']:,} "
        "training cut "
        f"points of {m['vehicles']:,} vehicles.",
        "",
        "## Cross-validation (training cut points)",
        "",
        "Uno's C truncated at 48 time units, integrated Brier score (6 to 48) and mean "
        "time-dependent AUC on one held-out cut per vehicle; challenge cost per vehicle on "
        "weighted cut points with a known class (lower is better).",
        "",
        "| Model | Uno's C | IBS | td-AUC | Cost per vehicle |",
        "|---|--:|--:|--:|--:|",
        *[
            f"| {LABEL[k]} | {v['uno_c']:.3f} | {v['ibs']:.4f} | {v['td_auc']:.3f} | "
            f"{v['cost_per_vehicle']:.2f} |"
            for k, v in m["cv"].items()
        ],
        "",
        "## Validation and test (one vehicle = its last readout)",
        "",
        "Probabilities are recalibrated on validation (prior shift), since validation and test "
        "cut vehicles closer to failure than a uniform cut; validation costs are therefore "
        "in-sample. Test is scored once.",
        "",
        "| Model | Validation cost (raw) | Validation cost (calibrated) | **Test cost** | Test "
        "alarms | Test AUC imminent | Test ECE |",
        "|---|--:|--:|--:|--:|--:|--:|",
        *[
            f"| {LABEL[k]} | {m['validation_raw'][k]['challenge_cost']:,} | "
            f"{m['validation_calibrated'][k]['challenge_cost']:,} | "
            f"**{m['test'][k]['challenge_cost']:,}** | {m['test'][k]['alarms']:,} | "
            f"{m['test'][k]['auc_imminent']:.3f} | {m['test'][k]['ece_imminent']:.3f} |"
            for k in MODELS
        ],
        "",
        "Constant decisions on test: "
        + ", ".join(f"always class {k[-1]} = {v:,}" for k, v in m["reference_test"].items())
        + ".",
        "",
        f"Best model on validation (calibrated): {LABEL[m['best_on_validation']]}.",
        "",
        "## What drives the Cox risk (best model)",
        "",
        "Mean absolute contribution to the log hazard on validation (coefficient x standardized "
        "value: the exact SHAP value of a linear model).",
        "",
        "| Feature | Mean abs contribution |",
        "|---|--:|",
        *[
            f"| `{d['feature']}` | {d['mean_abs_contribution']:.3f} |"
            for d in m["cox_contributions"]
        ],
        "",
        "## Why the tree models do not beat the baselines",
        "",
        "In cross-validation on training cut points LightGBM has the lowest cost per vehicle, "
        "but on validation and test the Cox model wins. Two reasons, partly checked: (1) the "
        "training cut points and the validation/test cut points follow different "
        "distributions (validation and test favor readouts close to the failure, see "
        "data/README.md), and the tree models lean on readouts so far and age, which describe "
        "the cut rather than the component (largest LightGBM SHAP values below); (2) censored "
        "readouts within 48 units of the end of the study were left out as unknown. Post-hoc "
        "check on validation only (test not reused): labelling them class 0, as the challenge "
        "defines it, raises the logistic regression's AUC from "
        f"{m['label_convention']['logistic_unknown']['auc_imminent']:.3f} to "
        f"{m['label_convention']['logistic_class_0']['auc_imminent']:.3f} but LightGBM's only "
        f"from {m['label_convention']['lightgbm_unknown']['auc_imminent']:.3f} to "
        f"{m['label_convention']['lightgbm_class_0']['auc_imminent']:.3f}, so it does not "
        "explain the trees' gap. The survival models treat those readouts as censored and are "
        "not affected. The project keeps the Cox model and does not retune on these results.",
        "",
        "LightGBM mean |SHAP| on validation (diagnostic):",
        "",
        "| Feature | Mean abs SHAP |",
        "|---|--:|",
        *[f"| `{d['feature']}` | {d['mean_abs_shap']:.3f} |" for d in m["shap"]],
        "",
    ]
    return "\n".join(lines)
