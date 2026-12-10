"""Smoke tests for the Streamlit app with streamlit.testing.v1.AppTest (versioned data/app)."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.fixture()
def at() -> AppTest:
    return AppTest.from_file(str(APP), default_timeout=120).run()


def test_app_renders_every_section_with_the_disclaimer(at: AppTest) -> None:
    assert not at.exception
    assert len(at.title) == 1
    assert [h.value for h in at.header] == [
        "1. Qué camiones revisar",
        "2. Costos y capacidad del taller",
        "3. Por qué este camión",
        "4. Vida del componente en la flota",
        "5. Resultados contra otros métodos",
        "6. ¿Cómo sería con señales reales?",
    ]
    assert "anonimizaron y alteraron" in at.warning[0].value
    labels = [e.label for e in at.expander]
    assert (
        labels[0].startswith("Guía rápida") and labels.count("Cómo leer y usar este gráfico") == 5
    )


def test_ranking_slider_sets_the_rows(at: AppTest) -> None:
    at.slider(key="n").set_value(10).run()
    assert not at.exception
    assert at.dataframe[0].value.shape[0] == 10


def test_costs_and_capacity_update_the_summary(at: AppTest) -> None:
    at.slider(key="failure").set_value(200).run()
    at.slider(key="cap").set_value(500).run()
    assert not at.exception
    text = " ".join(md.value for md in at.markdown)
    assert "lo óptimo es revisar" in text and "capacidad de 500" in text


def test_vehicle_and_specification_selectors(at: AppTest) -> None:
    second = at.selectbox(key="vid").options[1]
    at.selectbox(key="vid").set_value(int(second.split("camión ")[1])).run()
    at.selectbox(key="spec").set_value("Spec_7").run()
    assert not at.exception
    assert any("log-rank" in md.value for md in at.markdown)
