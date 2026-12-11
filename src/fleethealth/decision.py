"""From failure probabilities to an inspection decision (step 5.5).

For each vehicle the calibrated probabilities of the five windows give the expected challenge
cost of every decision: predicting class 0 (no inspection) or a class 1-4 (inspect, with that
urgency). Three rules are compared:

- Bayes rule: the decision with the lowest expected cost (no free parameter; it follows from the
  cost matrix: inspect when 200 p1 + 300 p2 + 400 p3 + 500 p4 exceeds the cost of a check);
- threshold rule: inspect when P(failure within 48 time units) >= t, with t chosen on
  validation, then applied once to test;
- capacity rule: the workshop can inspect at most k vehicles of the fleet snapshot; inspect the k
  vehicles with the largest expected saving (only if the saving is positive).

Costs are in the challenge's units (an unnecessary check costs 7 to 10; a missed or late failure
200 to 500). Validation decisions are in-sample (the probabilities were calibrated on it).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import polars as pl

from fleethealth.config import PROCESSED, REPORTS
from fleethealth.costs import COST_MATRIX, challenge_cost

log = logging.getLogger(__name__)

MODEL = "cox"  # best on validation in step 5.4
COMPARE = ("cox", "logistic")
THRESHOLDS = np.unique(np.concatenate([np.geomspace(1e-4, 1, 161), np.linspace(0, 1, 101)]))
CAPACITIES = (0, 50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5045)
REPORT_FILE = "decision.md"
METRICS_FILE = "decision.json"


def load_probs(split: str, model: str = MODEL, processed_dir: Path = PROCESSED):
    """(vehicle ids, labels, n x 5 calibrated probabilities) of a split."""
    df = pl.read_parquet(processed_dir / f"predictions_{split}.parquet")
    probs = df.select([f"{model}_p{k}" for k in range(5)]).to_numpy().astype(float)
    probs /= probs.sum(axis=1, keepdims=True)
    return df["vehicle_id"].to_numpy(), df["window_class"].to_numpy().astype(int), probs


def decision_costs(probs: np.ndarray, costs: np.ndarray = COST_MATRIX) -> np.ndarray:
    """Expected cost of predicting each class 0..4 (n x 5)."""
    return probs @ costs


def scaled_costs(check: float = 1.0, failure: float = 1.0) -> np.ndarray:
    """The challenge matrix with early alarms (above the diagonal) and late or missed alarms
    (below it) multiplied by `check` and `failure`: other prices, same structure."""
    upper = np.triu(np.ones((5, 5)), 1)
    lower = np.tril(np.ones((5, 5)), -1)
    return COST_MATRIX * (upper * check + lower * failure)


def options(probs: np.ndarray, costs: np.ndarray = COST_MATRIX) -> dict[str, np.ndarray]:
    """Per vehicle: risk, cost of not inspecting, best inspection class, its cost and the saving."""
    ec = decision_costs(probs, costs)
    best_alarm = 1 + ec[:, 1:].argmin(axis=1)
    alarm_cost = ec[np.arange(len(ec)), best_alarm]
    return {
        "risk": 1 - probs[:, 0],
        "cost_no_inspection": ec[:, 0],
        "alarm_class": best_alarm,
        "alarm_cost": alarm_cost,
        "saving": ec[:, 0] - alarm_cost,
    }


def bayes_decisions(probs: np.ndarray) -> np.ndarray:
    return decision_costs(probs).argmin(axis=1)


def threshold_decisions(probs: np.ndarray, t: float) -> np.ndarray:
    o = options(probs)
    return np.where(o["risk"] >= t, o["alarm_class"], 0)


def capacity_path(probs: np.ndarray, y: np.ndarray, costs: np.ndarray = COST_MATRIX) -> dict:
    """Realized and expected fleet cost after inspecting the first k vehicles of the ranking,
    for every k from 0 to the number with a positive expected saving (fast: cumulative sums)."""
    o = options(probs, costs)
    order = np.argsort(-o["saving"], kind="stable")
    order = order[o["saving"][order] > 0]
    base_real = float(costs[y, 0].sum())
    delta_real = costs[y[order], o["alarm_class"][order]] - costs[y[order], 0]
    real = base_real + np.concatenate([[0.0], np.cumsum(delta_real)])
    exp_ = float(o["cost_no_inspection"].sum()) - np.concatenate(
        [[0.0], np.cumsum(o["saving"][order])]
    )
    caught = np.concatenate([[0], np.cumsum(y[order] >= 1)])
    return {
        "inspections": np.arange(len(order) + 1),
        "realized": real,
        "expected": exp_,
        "caught": caught,
        "order": order,
        "alarm_class": o["alarm_class"],
    }


def capacity_decisions(probs: np.ndarray, k: int, costs: np.ndarray = COST_MATRIX) -> np.ndarray:
    """Inspect the k vehicles with the largest positive expected saving."""
    o = options(probs, costs)
    order = np.argsort(-o["saving"], kind="stable")
    chosen = order[: max(0, k)]
    chosen = chosen[o["saving"][chosen] > 0]
    pred = np.zeros(len(probs), dtype=int)
    pred[chosen] = o["alarm_class"][chosen]
    return pred


def expected_cost(probs: np.ndarray, pred: np.ndarray) -> float:
    return float(decision_costs(probs)[np.arange(len(pred)), pred].sum())


def summarize(probs: np.ndarray, y: np.ndarray | None, pred: np.ndarray) -> dict:
    out = {"inspections": int((pred >= 1).sum()), "expected_cost": expected_cost(probs, pred)}
    if y is not None:
        out["realized_cost"] = challenge_cost(y, pred)
        hits = (pred >= 1) & (y >= 1)
        out["failures_caught"] = int(hits.sum())
        out["failures"] = int((y >= 1).sum())
        out["false_alarms"] = int(((pred >= 1) & (y == 0)).sum())
    return out


def threshold_curve(probs: np.ndarray, y: np.ndarray, split: str, model: str) -> pl.DataFrame:
    rows = []
    for t in THRESHOLDS:
        rows.append(
            {"model": model, "split": split, "threshold": float(t)}
            | summarize(probs, y, threshold_decisions(probs, t))
        )
    return pl.DataFrame(rows)


def capacity_curve(probs: np.ndarray, y: np.ndarray, split: str, model: str) -> pl.DataFrame:
    n = len(probs)
    ks = sorted({min(k, n) for k in (*CAPACITIES, n)} | set(range(0, n + 1, 25)))
    rows = []
    for k in ks:
        rows.append(
            {"model": model, "split": split, "capacity": int(k)}
            | summarize(probs, y, capacity_decisions(probs, k))
        )
    return pl.DataFrame(rows)


def best_threshold(curve: pl.DataFrame) -> float:
    """Threshold with the lowest realized validation cost (ties: the highest, fewer checks)."""
    best = curve["realized_cost"].min()
    return float(curve.filter(pl.col("realized_cost") == best)["threshold"].max())


def run(processed_dir: Path = PROCESSED, reports_dir: Path = REPORTS) -> dict:
    """Curves for validation and test, the chosen threshold and the capacity table."""
    curves, caps, metrics = [], [], {"model": MODEL, "rules": {}, "capacity": {}}
    for model in COMPARE:
        for split in ("validation", "test"):
            _, y, p = load_probs(split, model, processed_dir)
            curves.append(threshold_curve(p, y, split, model))
            caps.append(capacity_curve(p, y, split, model))
    thr, cap = pl.concat(curves), pl.concat(caps)
    _, y_val, p_val = load_probs("validation", MODEL, processed_dir)
    _, y_test, p_test = load_probs("test", MODEL, processed_dir)
    t_star = best_threshold(
        thr.filter((pl.col("model") == MODEL) & (pl.col("split") == "validation"))
    )
    for split, y, p in (("validation", y_val, p_val), ("test", y_test, p_test)):
        metrics["rules"][split] = {
            "never_inspect": summarize(p, y, np.zeros(len(y), dtype=int)),
            "bayes": summarize(p, y, bayes_decisions(p)),
            "threshold": summarize(p, y, threshold_decisions(p, t_star)),
        }
        metrics["capacity"][split] = [
            {"capacity": k} | summarize(p, y, capacity_decisions(p, k))
            for k in CAPACITIES
            if k <= len(y)
        ]
    o = options(p_test)
    metrics |= {
        "threshold": t_star,
        "bayes_inspections_test": int((o["saving"] > 0).sum()),
        "test_vehicles": len(y_test),
        "break_even_note": "inspect when 200 p1 + 300 p2 + 400 p3 + 500 p4 > expected check cost",
    }
    thr.write_parquet(processed_dir / "decision_threshold_curve.parquet")
    cap.write_parquet(processed_dir / "decision_capacity_curve.parquet")
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / METRICS_FILE).write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    (reports_dir / REPORT_FILE).write_text(report(metrics), encoding="utf-8", newline="\n")
    log.info("decision: threshold %.4f, test %s", t_star, metrics["rules"]["test"])
    return metrics


def capacity_rows(cap: list[dict], fleet: int) -> list[str]:
    """Table rows with the capacity as a share of the `fleet` vehicles and the realized saving
    per inspection added since the previous capacity."""
    rows, prev = [], None
    for r in cap:
        if prev is None or r["inspections"] == prev["inspections"]:
            marginal = "—"
        else:
            saved = prev["realized_cost"] - r["realized_cost"]
            marginal = f"{saved / (r['inspections'] - prev['inspections']):.1f}"
        rows.append(
            f"| {r['capacity']:,} | {min(r['capacity'] / fleet, 1):.1%} | "
            f"{r['inspections']:,} | {r['failures_caught']:,} of "
            f"{r['failures']:,} | {r['realized_cost']:,} | {marginal} |"
        )
        prev = r
    return rows


def report(m: dict) -> str:
    """Markdown summary for reports/decision.md."""

    def rule_rows(split: str) -> list[str]:
        r = m["rules"][split]
        names = {
            "never_inspect": "Never inspect",
            "bayes": "Bayes rule (lowest expected cost)",
            "threshold": f"Threshold on P(failure within 48) >= {m['threshold']:.3f}",
        }
        return [
            f"| {names[k]} | {v['inspections']:,} | {v['failures_caught']:,} of "
            f"{v['failures']:,} | {v['false_alarms']:,} | {v['expected_cost']:,.0f} | "
            f"{v['realized_cost']:,} |"
            for k, v in r.items()
        ]

    head = [
        "| Rule | Inspections | Failures caught | False alarms | Expected cost | Realized cost |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    cap = m["capacity"]["test"]
    lines = [
        "# Inspection decision (step 5.5)",
        "",
        "Generated by `make evaluate` (`src/fleethealth/decision.py`) from the calibrated Cox "
        "probabilities (best model on validation). Costs in the challenge's units; one "
        "snapshot of the fleet, each vehicle at its last readout.",
        "",
        f"## Test ({m['test_vehicles']:,} vehicles; threshold chosen on validation)",
        "",
        *head,
        *rule_rows("test"),
        "",
        "## Validation (in-sample: the probabilities were calibrated on it)",
        "",
        *head,
        *rule_rows("validation"),
        "",
        "## Workshop capacity (test)",
        "",
        "The workshop inspects at most k vehicles of the snapshot: those with the largest "
        "positive expected saving. The test vehicles are different trucks, each seen once at "
        "its own moment of life, not a queue for one day: read k as a share of the fleet (when "
        "each truck comes in for service, check the component on the riskiest share), and turn "
        "it into checks a day with the fleet size and the days between services.",
        "",
        "| Capacity k | Share of fleet | Inspections | Failures caught | Realized cost | "
        "Saving per added inspection |",
        "|--:|--:|--:|--:|--:|--:|",
        *capacity_rows(cap, m["test_vehicles"]),
        "",
        "Broadly, the saving per added inspection falls as k grows, since the first "
        "inspections go to the riskiest vehicles; step to step it is noisy because test has "
        f"only {cap[0]['failures']:,} failures. The Bayes rule inspects every vehicle whose "
        "expected saving is "
        f"positive ({m['bayes_inspections_test']:,} of {m['test_vehicles']:,}); a smaller "
        "workshop stops earlier on the same ranking.",
        "",
        "Observation: the threshold tuned on validation did not transfer to test better than "
        "the Bayes rule, which has no free parameter; the project recommends the Bayes rule, "
        "capped by the workshop's capacity.",
        "",
        "Every cost is relative to the challenge matrix (an unnecessary check 7 to 10, a missed "
        "or late failure 200 to 500); with other prices the curves in "
        "`processed/decision_*_curve.parquet` (and the app's sliders) move the optimum.",
        "",
    ]
    return "\n".join(lines)
