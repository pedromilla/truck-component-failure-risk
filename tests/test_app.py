"""Smoke tests for the Streamlit app with streamlit.testing.v1.AppTest (versioned data/app)."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.fixture()
def at() -> AppTest:
    return AppTest.from_file(str(APP), default_timeout=120).run()


def _text(at: AppTest) -> str:
    return " ".join(md.value for md in at.markdown)


def test_app_renders_every_section_with_the_disclaimer(at: AppTest) -> None:
    assert not at.exception
    text = _text(at)
    assert '<div class="pm-hero"><h1>FleetHealth</h1>' in text
    titles = [
        "Qué camiones revisar",
        "Costos y capacidad del taller",
        "Por qué este camión",
        "Vida del componente en la flota",
        "Resultados contra otros métodos",
        "¿Cómo sería con señales reales?",
    ]
    positions = [
        text.index(f'<span class="pm-n">{i}</span><h2>{t}</h2>') for i, t in enumerate(titles, 1)
    ]
    assert positions == sorted(positions)
    assert "anonimizaron y alteraron" in text
    assert [e.label for e in at.expander] == [
        "Guía rápida: para qué sirve, por qué conviene y cómo usarla"
    ]
    assert text.count("**Cómo leerlo**") == 5
    assert len(at.get("plotly_chart")) == 5


def test_hero_figures_come_from_the_metrics(at: AppTest) -> None:
    hero = next(md.value for md in at.markdown if md.value.startswith('<div class="pm-hero"'))
    assert "<b>2.498</b>" in hero and "<b>36.867</b>" in hero and "56.100" in hero
    assert "<b>111 de 142</b>" in hero


def test_ranking_slider_sets_the_rows(at: AppTest) -> None:
    at.slider(key="n").set_value(10).run()
    assert not at.exception
    assert at.dataframe[0].value.shape[0] == 10


def test_costs_and_capacity_update_the_summary(at: AppTest) -> None:
    at.slider(key="failure").set_value(200).run()
    at.slider(key="cap").set_value(500).run()
    assert not at.exception
    text = _text(at)
    assert "lo óptimo es revisar" in text and "capacidad de 500" in text


def test_vehicle_and_specification_selectors(at: AppTest) -> None:
    second = at.selectbox(key="vid").options[1]
    at.selectbox(key="vid").set_value(int(second.split("camión ")[1])).run()
    at.selectbox(key="spec").set_value("Spec_7").run()
    assert not at.exception
    assert "log-rank" in _text(at)
