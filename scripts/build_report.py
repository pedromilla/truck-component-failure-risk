"""Static backup of the app: a Quarto page built from data/app/ (no Jupyter needed).

python scripts/build_report.py && quarto render report
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import polars as pl

from fleethealth import charts, decision, guide
from fleethealth.fmt import num, pct

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "app"
OUT = ROOT / "report"
# The app's own font files, copied next to the report: readers see the same type as in the app
# (charts included) without a request to a font service.
FONTS = ROOT / "app" / "static"
FONT_FACES = "".join(
    f'@font-face {{ font-family: "Fira Sans Extra Condensed"; font-weight: {w}; '
    f'font-display: swap;\n  src: url("fonts/fira-sans-extra-condensed-latin-{w}-normal.woff2") '
    'format("woff2"); }\n'
    for w in (400, 500, 600, 700)
)
STYLE = (
    FONT_FACES
    + """/* Palette D (Petrol & Copper), as in the app and the portfolio */
body { font-family: "Fira Sans Extra Condensed", "Roboto Condensed", "Arial Narrow", sans-serif;
       color: #102A2B; background: #F2F5F4; }
h1, h2, h3, .title { font-family: inherit; color: #0E4A4C; }
a { color: #A4521B; }
table { font-size: 0.92rem; }
/* Wide tables scroll sideways inside the page on phones instead of widening it */
@media (max-width: 575.98px) { main table { display: block; max-width: 100%; overflow-x: auto; } }
"""
)


def html(fig, first: bool = False) -> str:
    div = fig.to_html(full_html=False, include_plotlyjs="cdn" if first else False)
    return f"```{{=html}}\n{div}\n```\n"


def build() -> Path:
    tables = {p.stem: pl.read_parquet(p) for p in DATA.glob("*.parquet")}
    m = json.loads((DATA / "metrics.json").read_text(encoding="utf-8"))
    fleet = tables["fleet"]
    probs = fleet.select([f"p{k}" for k in range(5)]).to_numpy().astype(float)
    probs /= probs.sum(axis=1, keepdims=True)
    y = fleet["window_class"].to_numpy().astype(int)
    path = decision.capacity_path(probs, y)
    never = float(decision.COST_MATRIX[y, 0].sum())
    top = fleet.head(20)
    table = [
        "| Puesto | Camión | Edad (u.) | Falla en 6 u. | Falla en 48 u. | Urgencia sugerida |",
        "|--:|--:|--:|--:|--:|---|",
    ]
    for r in top.iter_rows(named=True):
        table.append(
            f"| {r['rank']} | {r['vehicle_id']} | {num(r['time_step'])} | {pct(r['p4'])} | "
            f"{pct(1 - r['p0'])} | {charts.URGENCY[r['alarm_class']]} |"
        )
    first = int(fleet["vehicle_id"][0])
    parts = [
        "---",
        'title: "FleetHealth: qué camiones revisar antes de que falle un componente"',
        'subtitle: "Respaldo estático de la app (sin controles interactivos)"',
        "lang: es",
        "format:",
        "  html:",
        "    theme: cosmo",
        "    css: style.css",
        "    toc: true",
        "    toc-title: Contenido",
        "---",
        "",
        "::: {.callout-warning}",
        guide.DISCLAIMER,
        ":::",
        "",
        guide.INTRO,
        "",
        "## En palabras simples",
        "",
        guide.why(m),
        "",
        "## Qué camiones revisar",
        "",
        *table,
        "",
        html(charts.risk_heatmap(fleet, n=20), first=True),
        "## Costo de la flota y capacidad del taller",
        "",
        "Cuando cada camión pasa por mantención, el taller decide si revisarle además el "
        "componente. Los camiones de prueba son camiones distintos, observados cada uno una vez "
        "en un momento distinto de su vida: no es una fila para un mismo día, por eso la "
        "capacidad se mide en porcentaje de la flota. Con los costos del desafío (revisar cuesta "
        "7 a 10; una falla en ruta, 200 a 500) conviene revisar al "
        f"{pct(int(path['inspections'][-1]) / len(y))} de mayor riesgo; el gráfico marca una "
        f"capacidad de {charts.CAPACITY_SHARE} %. La app permite cambiar los costos y la "
        "capacidad, y pasarla a revisiones por día para una flota concreta.",
        "",
        html(charts.cost_capacity_figure(path, charts.CAPACITY_SHARE, never, len(y))),
        f"## Por qué el camión {first}",
        "",
        html(charts.waterfall_figure(tables["contributions"], first)),
        "## Vida del componente en la flota",
        "",
        html(charts.km_figure(tables["km"], m["weibull"])),
        "## Resultados contra otros métodos",
        "",
        html(charts.results_figure(m)),
        guide.results_text(m),
        "",
        "## Cómo sería con señales reales",
        "",
        guide.REAL_SIGNALS,
        "",
        "---",
        "",
        "Datos: SCANIA Component X Dataset (Scania CV AB y Stockholm University, SND, CC BY 4.0). "
        "Tabla de costos: IDA 2024 Industrial Challenge. Código: licencia MIT.",
        "",
    ]
    OUT.mkdir(exist_ok=True)
    (OUT / "style.css").write_text(STYLE, encoding="utf-8", newline="\n")
    (OUT / "fonts").mkdir(exist_ok=True)
    for font in FONTS.glob("*.woff2"):
        shutil.copy2(font, OUT / "fonts" / font.name)
    (OUT / "_quarto.yml").write_text(
        'project:\n  type: website\n  output-dir: _site\n  resources:\n    - "fonts/*.woff2"\n'
        'website:\n  title: "FleetHealth"\n',
        encoding="utf-8",
        newline="\n",
    )
    out = OUT / "index.qmd"
    out.write_text("\n".join(parts), encoding="utf-8", newline="\n")
    return out


if __name__ == "__main__":
    print(build())
