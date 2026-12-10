"""Generated docs: blocks are injected in place and every figure comes from the metrics."""

from __future__ import annotations

from pathlib import Path

import pytest

from fleethealth import charts, docs

ROOT = Path(__file__).resolve().parents[1]


def test_inject_replaces_exactly_one_block() -> None:
    text = "a\n<!-- results:x:start -->\nold\n<!-- results:x:end -->\nb"
    assert docs.inject(text, "x", "new").count("new") == 1
    with pytest.raises(ValueError):
        docs.inject(text + text, "x", "new")


def test_blocks_quote_the_test_costs() -> None:
    m = docs.load()
    cox = m["test"]["cox"]["challenge_cost"]
    assert f"{cox:,}" in docs.results(m, "en")
    assert f"{cox:,}".replace(",", ".") in docs.tldr(m, "es")


def test_readmes_are_in_sync(tmp_path) -> None:
    m = docs.load()
    for name, lang in (("README.md", "en"), ("README.es.md", "es")):
        copy = tmp_path / name
        copy.write_text((ROOT / name).read_text(encoding="utf-8"), encoding="utf-8")
        docs.refresh(copy, m, lang)
        assert copy.read_text(encoding="utf-8") == (ROOT / name).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("name", "label"),
    [
        ("427_0_rate", "contador 427: ritmo medio"),
        ("spec_7_cat4", "especificación 7 = Cat4"),
        ("h167_recent_mean", "histograma 167: condición reciente"),
        ("time_step", "edad del componente"),
    ],
)
def test_feature_labels(name: str, label: str) -> None:
    assert charts.feature_label(name) == label
