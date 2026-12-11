"""Static PNG versions of the app charts for the README and the portfolio (`make figures`).

Needs kaleido and a local Chrome or Chromium.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

import polars as pl

from fleethealth import charts, decision
from fleethealth.config import APP_DATA, FIGURES

log = logging.getLogger(__name__)


def build(data_dir: Path = APP_DATA) -> dict:
    tables = {p.stem: pl.read_parquet(p) for p in data_dir.glob("*.parquet")}
    m = json.loads((data_dir / "metrics.json").read_text(encoding="utf-8"))
    fleet = tables["fleet"]
    p = fleet.select([f"p{k}" for k in range(5)]).to_numpy().astype(float)
    p /= p.sum(axis=1, keepdims=True)
    y = fleet["window_class"].to_numpy().astype(int)
    path = decision.capacity_path(p, y)
    never = float(decision.COST_MATRIX[y, 0].sum())
    first = int(fleet["vehicle_id"][0])
    return {
        "f1_supervivencia": charts.km_figure(tables["km"], m["weibull"], "Spec_7"),
        "f2_riesgo": charts.risk_heatmap(fleet, n=15),
        "f3_costo": charts.cost_capacity_figure(path, charts.CAPACITY_SHARE, never, len(y)),
        "f4_por_que": charts.waterfall_figure(tables["contributions"], first),
        "f5_resultados": charts.results_figure(m),
    }


def run(out_dir: Path = FIGURES, copy_to: Path | None = None) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, fig in build().items():
        path = out_dir / f"{name}.png"
        fig.write_image(path, width=1100, height=fig.layout.height or 560, scale=2)
        paths.append(path)
        if copy_to:
            copy_to.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, copy_to / path.name)
    log.info("wrote %s", [p.name for p in paths])
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--copy-to", type=Path, help="also copy the PNGs to this folder")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(copy_to=args.copy_to)


if __name__ == "__main__":
    main()
