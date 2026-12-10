"""App charts with Spanish labels, shared by the app, `make figures` and the static report.

Light module (numpy, plotly and polars only): no model is trained or loaded here.
"""

from __future__ import annotations

import re

import numpy as np
import plotly.graph_objects as go
import polars as pl

from fleethealth.viz import CHART, CONTEXT_GRAY, PALETTE, apply_theme

WINDOW_LABEL = {
    4: "en las próximas 6 u.",
    3: "entre 6 y 12 u.",
    2: "entre 12 y 24 u.",
    1: "entre 24 y 48 u.",
    0: "después de 48 u. o nunca",
}
URGENCY = {
    4: "Inmediata (falla en 6 u.)",
    3: "Alta (6 a 12 u.)",
    2: "Media (12 a 24 u.)",
    1: "Baja (24 a 48 u.)",
    0: "No revisar",
}
MODEL_LABEL = {
    "cox": "Cox de riesgos proporcionales (este proyecto)",
    "rsf": "Random Survival Forest",
    "logistic": "Baseline: logística sobre la última lectura",
    "xgboost_aft": "XGBoost AFT",
    "lightgbm": "LightGBM multiclase",
    "weibull": "Baseline: Weibull de flota (solo edad)",
}
_STAT = {
    "rate": "ritmo medio",
    "slope_w40": "pendiente reciente",
    "slope_w10": "pendiente de corto plazo",
    "accel": "aceleración",
}
_HIST = {
    "mean": "condición media",
    "tail": "cola superior",
    "recent_mean": "condición reciente",
    "recent_tail": "cola superior reciente",
    "std": "dispersión",
    "total": "total",
}


def feature_label(name: str) -> str:
    """Spanish label of an anonymized model input (patterns, not physical causes)."""
    if name == "rest":
        return "resto de las variables"
    if name == "time_step":
        return "edad del componente"
    if name == "n_readouts":
        return "lecturas registradas"
    if m := re.fullmatch(r"spec_(\d)_cat(\d+)", name):
        return f"especificación {m[1]} = Cat{m[2]}"
    if m := re.fullmatch(r"(\d+)_0_(\w+)", name):
        return f"contador {m[1]}: {_STAT.get(m[2], m[2])}"
    if m := re.fullmatch(r"h(\d+)_(\w+)", name):
        return f"histograma {m[1]}: {_HIST.get(m[2], m[2])}"
    return name


def _finish(fig: go.Figure) -> go.Figure:
    fig.update_layout(separators=",.")
    return apply_theme(fig)


def km_figure(km: pl.DataFrame, weibull: dict, spec: str = "fleet") -> go.Figure:
    """V1: Kaplan-Meier of time to repair (fleet or by specification) and the fleet Weibull."""
    fig = go.Figure()
    fleet = km.filter(pl.col("spec") == "fleet").sort("t")
    t = fleet["t"].to_numpy()
    if spec == "fleet":
        fig.add_trace(
            go.Scatter(
                x=np.concatenate([t, t[::-1]]),
                y=np.concatenate([fleet["upper"].to_numpy(), fleet["lower"].to_numpy()[::-1]]),
                fill="toself",
                fillcolor="rgba(14,90,92,0.15)",
                line={"width": 0},
                hoverinfo="skip",
                name="Intervalo 95 %",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=t,
                y=fleet["survival"].to_numpy(),
                mode="lines",
                line={"shape": "hv", "color": PALETTE["secondary"], "width": 2.5},
                name="Kaplan-Meier de la flota",
            )
        )
    else:
        part = km.filter(pl.col("spec") == spec)
        cats = (
            part.group_by("category")
            .agg(pl.col("vehicles").first())
            .sort("vehicles", descending=True)
        )
        for i, (cat, n) in enumerate(cats.iter_rows()):
            c = part.filter(pl.col("category") == cat).sort("t")
            fig.add_trace(
                go.Scatter(
                    x=c["t"].to_numpy(),
                    y=c["survival"].to_numpy(),
                    mode="lines",
                    line={"shape": "hv", "color": (CHART * 4)[i], "width": 2},
                    name=f"{cat} ({n:,} camiones)".replace(",", "."),
                )
            )
    beta, eta = weibull["beta"], weibull["eta"]
    fig.add_trace(
        go.Scatter(
            x=t,
            y=np.exp(-((t / eta) ** beta)),
            mode="lines",
            line={"color": PALETTE["accent"], "dash": "dash", "width": 2},
            name=f"Weibull de la flota (β = {beta:.2f})".replace(".", ","),
        )
    )
    title = "Probabilidad de que el componente siga sin reparación"
    if spec != "fleet":
        title += f", por {spec.replace('Spec_', 'especificación ')}"
    fig.update_layout(
        title=title,
        xaxis={"title": "Unidades de tiempo de operación (anonimizadas)"},
        yaxis={"title": "Sin reparación", "tickformat": ".0%", "range": [0, 1.02]},
        legend={"orientation": "h", "y": -0.25},
    )
    return _finish(fig)


def risk_heatmap(fleet: pl.DataFrame, n: int = 20) -> go.Figure:
    """V2: window probabilities of the n vehicles first in the ranking."""
    top = fleet.sort("rank").head(n)
    cols = [4, 3, 2, 1]
    z = np.column_stack([top[f"p{k}"].to_numpy() for k in cols])
    labels = [f"#{r} · camión {v}" for r, v in zip(top["rank"], top["vehicle_id"], strict=True)]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=[WINDOW_LABEL[k] for k in cols],
            y=labels,
            colorscale=[[0, PALETTE["surface"]], [1, PALETTE["accent"]]],
            zmin=0,
            text=[[f"{v:.0%}" for v in row] for row in z],
            texttemplate="%{text}",
            colorbar={"title": "Probabilidad", "tickformat": ".0%"},
            hovertemplate="%{y}<br>Falla %{x}: %{z:.1%}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Probabilidad de falla por ventana: los {n} camiones primeros del ranking",
        xaxis={"title": "Cuándo fallaría el componente", "side": "top"},
        yaxis={"autorange": "reversed", "automargin": True},
        height=max(360, 26 * n + 160),
    )
    return _finish(fig)


def cost_capacity_figure(path: dict, capacity: int, never_cost: float) -> go.Figure:
    """V3: fleet cost after inspecting the first k vehicles of the ranking."""
    k = path["inspections"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=k,
            y=path["realized"],
            mode="lines",
            name="Costo real (con lo que pasó)",
            line={"color": PALETTE["accent"], "width": 2.5},
            customdata=path["caught"],
            hovertemplate="%{x} inspecciones: costo %{y:,.0f}<br>%{customdata} fallas "
            "detectadas<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=k,
            y=path["expected"],
            mode="lines",
            name="Costo esperado por el modelo",
            line={"color": PALETTE["secondary"], "dash": "dash", "width": 2},
        )
    )
    fig.add_hline(
        y=never_cost,
        line={"dash": "dot", "color": PALETTE["text_muted"]},
        annotation_text="Sin inspecciones",
        annotation_position="top right",
    )
    cap = min(capacity, int(k[-1]))
    fig.add_vline(x=cap, line={"color": PALETTE["text"], "width": 1.5})
    fig.add_annotation(
        x=cap,
        y=1,
        yref="paper",
        text=f"Capacidad: {cap:,}".replace(",", "."),
        showarrow=False,
        xanchor="left",
        yanchor="top",
    )
    fig.add_trace(
        go.Scatter(
            x=[k[-1]],
            y=[path["realized"][-1]],
            mode="markers",
            name="Óptimo sin límite",
            marker={"size": 12, "color": PALETTE["emphasis"], "symbol": "star"},
        )
    )
    fig.update_layout(
        title="Costo de la flota según cuántos camiones inspecciona el taller",
        xaxis={"title": "Camiones inspeccionados (los primeros del ranking)"},
        yaxis={"title": "Costo total (unidades del desafío)", "rangemode": "tozero"},
        legend={"orientation": "h", "y": -0.22},
    )
    return _finish(fig)


def _signed(v: float) -> str:
    return f"{v:+.2f}".replace(".", ",").replace("-", "\u2212")


def waterfall_figure(contrib: pl.DataFrame, vehicle_id: int) -> go.Figure:
    """V4: why this vehicle: its largest contributions to the Cox log hazard, largest first."""
    rows = contrib.filter(pl.col("vehicle_id") == vehicle_id).sort("rank")
    labels = [feature_label(f) for f in rows["feature"]]
    values = rows["value"].to_numpy()
    total = float(values.sum())
    xs = np.cumsum(np.concatenate([[0.0], values]))
    span = max(xs.max(), total, 0) - min(xs.min(), total, 0)
    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            y=[*labels, "Total frente al camión promedio"],
            x=[*values, total],
            measure=[*["relative"] * len(values), "total"],
            increasing={"marker": {"color": PALETTE["accent"]}},
            decreasing={"marker": {"color": PALETTE["secondary"]}},
            totals={"marker": {"color": PALETTE["emphasis"]}},
            text=[_signed(v) for v in [*values, total]],
            textposition="outside",
            hovertemplate="%{y}: %{x:+.2f}<extra></extra>",
        )
    )
    ratio = f"{np.exp(total):.1f}".replace(".", ",")
    fig.update_layout(
        title=f"Por qué el camión {vehicle_id} tiene este riesgo ({ratio} veces el promedio)",
        xaxis={
            "title": "Aporte al logaritmo del riesgo (positivo: más riesgo)",
            "range": [min(xs.min(), total, 0) - 0.08 * span, max(xs.max(), total, 0) + 0.18 * span],
        },
        yaxis={"automargin": True, "autorange": "reversed"},
        height=540,
        margin={"b": 70},
        showlegend=False,
    )
    return _finish(fig)


def results_figure(metrics: dict) -> go.Figure:
    """Test cost of every model, the constant decision and published results."""
    rows = [(MODEL_LABEL[m], v["challenge_cost"], "own") for m, v in metrics["test"].items()]
    rows.append(("Nunca inspeccionar", metrics["reference_test"]["always_0"], "ref"))
    rows += [(d["label_es"], d["test_cost"], "lit") for d in metrics["literature"]]
    rows.sort(key=lambda r: -r[1])
    color = {"own": CONTEXT_GRAY, "ref": PALETTE["text_muted"], "lit": "#C9D3D0"}
    colors = [PALETTE["accent"] if r[0] == MODEL_LABEL["cox"] else color[r[2]] for r in rows]
    fig = go.Figure(
        go.Bar(
            x=[r[1] for r in rows],
            y=[r[0] for r in rows],
            orientation="h",
            marker_color=colors,
            text=[f"{r[1]:,}".replace(",", ".") for r in rows],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Costo del desafío en los 5.045 camiones de prueba (menor es mejor)",
        xaxis={
            "title": "Costo total (unidades del desafío)",
            "range": [0, max(r[1] for r in rows) * 1.14],
        },
        yaxis={"automargin": True},
        height=560,
        showlegend=False,
    )
    return _finish(fig)
