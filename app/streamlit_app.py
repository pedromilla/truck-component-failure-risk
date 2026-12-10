"""FleetHealth: which trucks to inspect before an engine component fails (Spanish interface).

Reads the precomputed tables in data/app/ (built by `make evaluate`); it never trains a model.
Decisions with other costs or capacities are recomputed from the stored probabilities.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import streamlit as st

from fleethealth import charts, decision, fmt, guide, viz

# Streamlit reruns this script after a push but keeps the package's modules in memory (they live
# outside app/, so its watcher skips them): reload them so a redeploy never mixes old and new code.
for _module in (fmt, viz, charts, decision, guide):
    importlib.reload(_module)
num, pct = fmt.num, fmt.pct

DATA = Path(__file__).resolve().parents[1] / "data" / "app"
PLOTLY_CONFIG = {"displaylogo": False}

st.set_page_config(page_title="FleetHealth", layout="wide")


@st.cache_data(show_spinner=False)
def load() -> dict:
    tables = {p.stem: pl.read_parquet(p) for p in DATA.glob("*.parquet")}
    tables["metrics"] = json.loads((DATA / "metrics.json").read_text(encoding="utf-8"))
    return tables


def how_to_read(text: str) -> None:
    with st.expander("Cómo leer y usar este gráfico"):
        st.markdown(text)


def plot(fig) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config=PLOTLY_CONFIG)


def probabilities(fleet: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    p = fleet.select([f"p{k}" for k in range(5)]).to_numpy().astype(float)
    return p / p.sum(axis=1, keepdims=True), fleet["window_class"].to_numpy().astype(int)


def quick_guide(m: dict) -> None:
    with st.expander("Guía rápida: para qué sirve, por qué conviene y cómo usarla", expanded=True):
        t1, t2, t3 = st.tabs(["Por qué conviene", "Cómo usarla", "Palabras clave"])
        t1.markdown(guide.why(m))
        t2.markdown(guide.HOW_TO)
        t3.markdown(guide.GLOSSARY)


def section_ranking(d: dict) -> None:
    st.header("1. Qué camiones revisar")
    how_to_read(guide.RANKING)
    fleet = d["fleet"]
    n = st.slider("Camiones a mostrar", 10, 50, 20, step=5, key="n")
    top = fleet.head(n)
    table = top.select(
        pl.col("rank").alias("puesto"),
        pl.col("vehicle_id").alias("camión"),
        pl.col("time_step").round(0).cast(pl.Int32).alias("edad (u.)"),
        (pl.col("p4") * 100).round(1).alias("falla en 6 u. (%)"),
        ((1 - pl.col("p0")) * 100).round(1).alias("falla en 48 u. (%)"),
        pl.col("alarm_class")
        .replace_strict(charts.URGENCY, return_dtype=pl.String)
        .alias("urgencia sugerida"),
        pl.col("saving").round(1).alias("ahorro esperado"),
        pl.col("window_class")
        .replace_strict(charts.WINDOW_LABEL, return_dtype=pl.String)
        .alias("qué pasó después: falló"),
    )
    st.dataframe(table, hide_index=True, width="stretch")
    inspect = int(fleet["inspect"].sum())
    st.markdown(
        f"**Resumen:** con los costos del desafío conviene revisar {num(inspect)} de "
        f"{num(fleet.height)} camiones; los {num(n)} primeros tienen una probabilidad media de "
        f"falla en 48 u. de {pct(float((1 - top['p0']).mean()))}."
    )
    full = fleet.select(
        "rank", "vehicle_id", "time_step", "p4", "p3", "p2", "p1", "p0", "saving", "alarm_class"
    )
    st.download_button(
        "Descargar el ranking completo (CSV)",
        full.write_csv().encode(),
        "fleethealth_ranking.csv",
        "text/csv",
    )
    plot(charts.risk_heatmap(fleet, n=min(n, 25)))


def section_costs(d: dict) -> None:
    st.header("2. Costos y capacidad del taller")
    how_to_read(guide.COSTS)
    c1, c2, c3 = st.columns(3)
    check = c1.slider(
        "Costo de revisar un camión sano", 1, 50, 7, key="check", help="El desafío usa 7 a 10."
    )
    failure = c2.slider(
        "Costo de una falla en ruta sin aviso",
        100,
        2000,
        500,
        step=50,
        key="failure",
        help="El desafío usa 200 a 500 según cuán tarde llegue el aviso.",
    )
    fleet = d["fleet"]
    probs, y = probabilities(fleet)
    costs = decision.scaled_costs(check / 7, failure / 500)
    path = decision.capacity_path(probs, y, costs)
    optimum = int(path["inspections"][-1])
    cap = c3.slider(
        "Capacidad del taller (camiones por ronda)",
        0,
        fleet.height,
        min(1000, fleet.height),
        step=50,
        key="cap",
    )
    never = float(costs[y, 0].sum())
    plot(charts.cost_capacity_figure(path, cap, never))
    k = min(cap, optimum)
    st.markdown(
        f"**Resumen:** con estos costos lo óptimo es revisar {num(optimum)} camiones. Con una "
        f"capacidad de {num(cap)}, se revisan {num(k)}, se detectan {num(int(path['caught'][k]))} "
        f"de {num(int((y >= 1).sum()))} fallas y el costo total es {num(path['realized'][k])}, "
        f"frente a {num(never)} sin revisar ninguno ({pct((never - path['realized'][k]) / never)} "
        "menos)."
    )


def section_why(d: dict) -> None:
    st.header("3. Por qué este camión")
    how_to_read(guide.WATERFALL)
    fleet = d["fleet"].head(100)
    labels = {
        int(v): f"#{r} · camión {v}"
        for r, v in zip(fleet["rank"], fleet["vehicle_id"], strict=True)
    }
    vid = st.selectbox(
        "Camión (los 100 primeros del ranking)", list(labels), format_func=labels.get, key="vid"
    )
    row = d["fleet"].filter(pl.col("vehicle_id") == vid).row(0, named=True)
    plot(charts.waterfall_figure(d["contributions"], vid))
    st.markdown(
        f"**Resumen:** el camión {vid} tiene {num(row['time_step'])} u. de operación y "
        f"{num(row['n_readouts'])} lecturas. Probabilidad de falla en 6 u.: {pct(row['p4'])}; "
        f"en 48 u.: {pct(1 - row['p0'])}. Urgencia sugerida: "
        f"{charts.URGENCY[row['alarm_class']].lower()}. "
        f"Qué pasó después: el componente falló {charts.WINDOW_LABEL[row['window_class']]}."
    )


def section_life(d: dict) -> None:
    st.header("4. Vida del componente en la flota")
    how_to_read(guide.KM)
    m = d["metrics"]
    specs = ["fleet", *[r["spec"] for r in sorted(m["logrank"], key=lambda r: r["spec"])]]
    names = {
        "fleet": "Flota completa",
        **{s: s.replace("Spec_", "Especificación ") for s in specs[1:]},
    }
    spec = st.selectbox("Ver por", specs, format_func=names.get, key="spec")
    plot(charts.km_figure(d["km"], m["weibull"], spec))
    w = m["weibull"]
    text = (
        f"**Resumen:** en {num(m['vehicles_train'])} camiones de entrenamiento hubo "
        f"{num(m['repairs'])} reparaciones del componente. La Weibull de la flota tiene β = "
        f"{num(w['beta'], decimals=2)} (intervalo 95 %: {num(w['beta_lower'], decimals=2)} a "
        f"{num(w['beta_upper'], decimals=2)}): el componente se desgasta con el uso."
    )
    if spec != "fleet":
        lr = next(r for r in m["logrank"] if r["spec"] == spec)
        verdict = "difiere entre categorías" if lr["p_value"] < 0.01 else "no difiere claramente"
        text += (
            f" Según la prueba log-rank, la vida del componente {verdict} "
            f"(p = {lr['p_value']:.1g})."
        )
    st.markdown(text)


def section_results(d: dict) -> None:
    st.header("5. Resultados contra otros métodos")
    how_to_read(guide.RESULTS)
    plot(charts.results_figure(d["metrics"]))
    st.markdown("**Resumen:**\n" + guide.results_text(d["metrics"]))
    st.caption(
        "Resultados publicados: [Dimidov et al., arXiv 2606.12486]"
        f"({d['metrics']['literature_url']})."
    )


def section_real() -> None:
    st.header("6. ¿Cómo sería con señales reales?")
    st.markdown(guide.REAL_SIGNALS)


def main() -> None:
    d = load()
    st.title("FleetHealth: qué camiones revisar antes de que falle un componente")
    st.warning(guide.DISCLAIMER)
    st.markdown(guide.INTRO)
    quick_guide(d["metrics"])
    section_ranking(d)
    section_costs(d)
    section_why(d)
    section_life(d)
    section_results(d)
    section_real()
    st.caption(
        "Datos: SCANIA Component X Dataset (Scania CV AB y Stockholm University, SND, CC BY 4.0). "
        "Tabla de costos: IDA 2024 Industrial Challenge. Código: licencia MIT. La app lee "
        "resultados precalculados y no entrena modelos."
    )


main()
