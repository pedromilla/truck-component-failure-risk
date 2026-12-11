"""FleetHealth: which trucks to inspect before an engine component fails (Spanish interface).

Reads the precomputed tables in data/app/ (built by `make evaluate`); it never trains a model.
Decisions with other costs or capacities are recomputed from the stored probabilities.

Layout (panel mode, docs/evaluacion-ux.md of the portfolio): a hero band with the result, then
one card per section with its conclusion first, the controls and reading tips on the left and
the chart on the right.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import streamlit as st

from fleethealth import charts, decision, fmt, guide, ui, viz

# Streamlit reruns this script after a push but keeps the package's modules in memory (they live
# outside app/, so its watcher skips them): reload them so a redeploy never mixes old and new code.
for _module in (fmt, viz, charts, decision, guide, ui):
    importlib.reload(_module)
num, pct = fmt.num, fmt.pct

DATA = Path(__file__).resolve().parents[1] / "data" / "app"
REPO = "https://github.com/pedromilla/truck-component-failure-risk"
SECTIONS = [
    ("Qué camiones revisar", "ranking"),
    ("Costos y capacidad del taller", "costos"),
    ("Por qué este camión", "por-que"),
    ("Vida del componente", "vida"),
    ("Resultados contra otros métodos", "resultados"),
    ("Con señales reales", "senales-reales"),
]

st.set_page_config(page_title="FleetHealth", layout="wide")


@st.cache_data(show_spinner=False)
def load() -> dict:
    tables = {p.stem: pl.read_parquet(p) for p in DATA.glob("*.parquet")}
    tables["metrics"] = json.loads((DATA / "metrics.json").read_text(encoding="utf-8"))
    return tables


def probabilities(fleet: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    p = fleet.select([f"p{k}" for k in range(5)]).to_numpy().astype(float)
    return p / p.sum(axis=1, keepdims=True), fleet["window_class"].to_numpy().astype(int)


def hero(m: dict) -> None:
    dec = m["decision"]["rules"]["test"]["bayes"]
    never, cox = m["reference_test"]["always_0"], m["test"]["cox"]["challenge_cost"]
    ui.hero(
        "FleetHealth",
        "A qué camiones revisarles un componente del motor cuando pasan por mantención, para "
        "que no falle en ruta, gastando lo menos posible entre revisiones innecesarias y fallas "
        "sin aviso.",
        [
            (
                pct(dec["inspections"] / guide.len_fleet(m)),
                f"de la flota conviene revisar ({num(dec['inspections'])} de "
                f"{num(guide.len_fleet(m))} camiones)",
            ),
            (
                num(cox),
                f"costo total, frente a {num(never)} sin revisar ({pct((never - cox) / never)} "
                "menos)",
            ),
            (f"{num(dec['failures_caught'])} de {num(dec['failures'])}", "fallas detectadas"),
        ],
    )
    st.caption(
        "Resultados en camiones que el modelo nunca vio, con la tabla de costos del desafío."
    )


def quick_guide(m: dict) -> None:
    with ui.note("aviso"):
        st.markdown(guide.DISCLAIMER)
    with st.expander("Guía rápida: para qué sirve, por qué conviene y cómo usarla"):
        t1, t2, t3 = st.tabs(["Por qué conviene", "Cómo usarla", "Palabras clave"])
        t1.markdown(guide.why(m))
        t2.markdown(guide.HOW_TO)
        t3.markdown(guide.GLOSSARY)


def section_ranking(d: dict) -> None:
    fleet = d["fleet"]
    with ui.card("ranking"):
        head = st.empty()
        side, main = ui.columns()
        with side, ui.side_panel("ranking", guide.TIPS["ranking"], guide.RANKING):
            n = st.slider("Camiones a mostrar", 10, 50, 20, step=5, key="n")
            full = fleet.select(
                "rank",
                "vehicle_id",
                "time_step",
                "p4",
                "p3",
                "p2",
                "p1",
                "p0",
                "saving",
                "alarm_class",
            )
            st.download_button(
                "Descargar el ranking completo (CSV)",
                full.write_csv().encode(),
                "fleethealth_ranking.csv",
                "text/csv",
                width="stretch",
            )
        top = fleet.head(n)
        inspect = num(int(fleet["inspect"].sum()))
        with head.container():
            ui.section_head(
                1,
                "Qué camiones revisar",
                "ranking",
                f"Con los costos del desafío conviene revisar {ui.b(inspect)}"
                f" de {num(fleet.height)} camiones; los {num(n)} primeros tienen una probabilidad "
                f"media de falla en 48 u. de {ui.b(pct(float((1 - top['p0']).mean())))}.",
            )
        with main:
            tab_map, tab_table = st.tabs(["Mapa de calor", "Tabla"])
            with tab_map:
                shown = min(n, 25)
                ui.plot(
                    charts.risk_heatmap(fleet, n=shown),
                    "Cada fila es un camión (#puesto · número); cada columna, cuándo fallaría."
                    + (" Se muestran los 25 primeros; la tabla tiene todos." if n > 25 else ""),
                )
            with tab_table:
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


def section_costs(d: dict) -> None:
    fleet = d["fleet"]
    n = fleet.height
    probs, y = probabilities(fleet)
    with ui.card("costs"):
        head = st.empty()
        side, main = ui.columns()
        with side, ui.side_panel("costs", guide.TIPS["costs"], guide.COSTS):
            check = st.slider(
                "Costo de revisar un camión sano",
                1,
                50,
                7,
                key="check",
                help="El desafío usa 7 a 10.",
            )
            failure = st.slider(
                "Costo de una falla en ruta sin aviso",
                100,
                2000,
                500,
                step=50,
                key="failure",
                help="El desafío usa 200 a 500 según cuán tarde llegue el aviso.",
            )
            share = st.slider(
                "Capacidad del taller (% de la flota)",
                0,
                100,
                charts.CAPACITY_SHARE,
                step=5,
                key="cap",
                help="Qué parte de los camiones que pasan por mantención puede revisar además el "
                "componente.",
            )
            with st.popover("Llevarlo a tu taller", width="stretch"):
                st.caption("Valores de ejemplo, no del desafío: pon los de tu flota.")
                trucks = st.number_input(
                    "Camiones de la flota", 10, 20000, 500, step=10, key="trucks"
                )
                days = st.number_input(
                    "Días entre mantenciones de cada camión", 7, 365, 90, step=1, key="days"
                )
        costs = decision.scaled_costs(check / 7, failure / 500)
        path = decision.capacity_path(probs, y, costs)
        optimum = int(path["inspections"][-1])
        never = float(costs[y, 0].sum())
        room = round(share / 100 * n)
        k = min(room, optimum)
        used = (
            f"alcanza para el óptimo: se revisan {num(k)}"
            if room >= optimum
            else (f"se revisan {num(k)}")
        )
        with head.container():
            ui.section_head(
                2,
                "Costos y capacidad del taller",
                "costos",
                f"Con estos costos conviene revisar al {ui.b(pct(optimum / n))} de la flota "
                f"({num(optimum)} de {num(n)} camiones). Con una capacidad del {share} % {used}, "
                f"se detectan {num(int(path['caught'][k]))} de "
                f"{num(int((y >= 1).sum()))} fallas y el costo baja a "
                f"{ui.b(num(path['realized'][k]))}, frente a {num(never)} sin revisar "
                f"({pct((never - path['realized'][k]) / never)} menos).",
            )
        with main:
            ui.plot(
                charts.cost_capacity_figure(path, share, never, n),
                "Revisando primero a los camiones de mayor riesgo.",
                height=420,
            )
            with ui.note("taller"):
                st.markdown(guide.workshop_text(trucks, days, k / n, optimum / n))


def section_why(d: dict) -> None:
    fleet = d["fleet"].head(100)
    labels = {
        int(v): f"#{r} · camión {v}"
        for r, v in zip(fleet["rank"], fleet["vehicle_id"], strict=True)
    }
    with ui.card("why"):
        head = st.empty()
        side, main = ui.columns()
        with side, ui.side_panel("why", guide.TIPS["why"], guide.WATERFALL):
            vid = st.selectbox(
                "Camión (los 100 primeros del ranking)",
                list(labels),
                format_func=labels.get,
                key="vid",
            )
        row = d["fleet"].filter(pl.col("vehicle_id") == vid).row(0, named=True)
        with head.container():
            ui.section_head(
                3,
                "Por qué este camión",
                "por-que",
                f"El camión {vid} tiene {num(row['time_step'])} u. de operación y "
                f"{num(row['n_readouts'])} lecturas. Probabilidad de falla en 6 u.: "
                f"{ui.b(pct(row['p4']))}; en 48 u.: {ui.b(pct(1 - row['p0']))}. Urgencia "
                f"sugerida: {charts.URGENCY[row['alarm_class']].lower()}. Qué pasó después: el "
                f"componente falló {charts.WINDOW_LABEL[row['window_class']]}.",
            )
        with main:
            ui.plot(
                charts.waterfall_figure(d["contributions"], vid),
                "Positivo: más riesgo que el camión promedio; negativo: menos.",
            )


def section_life(d: dict) -> None:
    m = d["metrics"]
    specs = ["fleet", *[r["spec"] for r in sorted(m["logrank"], key=lambda r: r["spec"])]]
    names = {
        "fleet": "Flota completa",
        **{s: s.replace("Spec_", "Especificación ") for s in specs[1:]},
    }
    w = m["weibull"]
    with ui.card("life"):
        head = st.empty()
        side, main = ui.columns()
        with side, ui.side_panel("life", guide.TIPS["life"], guide.KM):
            spec = st.selectbox("Ver por", specs, format_func=names.get, key="spec")
        text = (
            f"En {num(m['vehicles_train'])} camiones de entrenamiento hubo "
            f"{num(m['repairs'])} reparaciones del componente. La Weibull de la flota tiene "
            f"{ui.b('β = ' + num(w['beta'], decimals=2))} (intervalo 95 %: "
            f"{num(w['beta_lower'], decimals=2)} a {num(w['beta_upper'], decimals=2)}): el "
            "componente se desgasta con el uso."
        )
        if spec != "fleet":
            lr = next(r for r in m["logrank"] if r["spec"] == spec)
            verdict = (
                "difiere entre categorías" if lr["p_value"] < 0.01 else "no difiere claramente"
            )
            text += (
                f" Según la prueba log-rank, la vida del componente {verdict} "
                f"(p = {lr['p_value']:.1g})."
            )
        with head.container():
            ui.section_head(4, "Vida del componente en la flota", "vida", text)
        with main:
            ui.plot(charts.km_figure(d["km"], w, spec), height=420)


def section_results(d: dict) -> None:
    m = d["metrics"]
    cox, never = m["test"]["cox"]["challenge_cost"], m["reference_test"]["always_0"]
    best = min(x["test_cost"] for x in m["literature"])
    with ui.card("results"):
        ui.section_head(
            5,
            "Resultados contra otros métodos",
            "resultados",
            f"El modelo de Cox cuesta {ui.b(num(cox))} en camiones nunca vistos, frente a "
            f"{num(never)} sin revisar, y queda a {ui.b(pct(abs(cox - best) / best))} del mejor "
            "resultado publicado en el mismo conjunto.",
        )
        side, main = ui.columns()
        with (
            side,
            ui.side_panel(
                "results",
                guide.TIPS["results"],
                guide.RESULTS + "\n\n" + guide.results_text(m),
            ),
        ):
            pass
        with main:
            ui.plot(charts.results_figure(m), height=520)
            st.caption(
                "Resultados publicados: [Dimidov et al., arXiv 2606.12486]"
                f"({m['literature_url']}), no recalculados aquí."
            )


def section_real() -> None:
    with ui.card("real"):
        ui.section_head(6, "¿Cómo sería con señales reales?", "senales-reales")
        st.markdown(guide.REAL_SIGNALS)


def main() -> None:
    d = load()
    ui.page_style()
    ui.sidebar(
        "FleetHealth",
        "Qué camiones revisar antes de que falle un componente.",
        SECTIONS,
        "**Datos.** SCANIA Component X (CC BY 4.0), anonimizados por sus autores: muestran "
        f"patrones, no causas físicas.\n\n[Código]({REPO}) · "
        "[Portafolio](https://pedromilla.github.io)",
    )
    hero(d["metrics"])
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
