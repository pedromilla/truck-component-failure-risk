"""Ingestion: column layout from the dataset paper, typed lazy reading and contracts."""

from __future__ import annotations

import numpy as np
import pandera.errors
import polars as pl
import pytest

from fleethealth import ingest
from fleethealth.schemas import LABELS_SCHEMA, SPECS_SCHEMA, TTE_SCHEMA, readouts_schema


def test_feature_layout_matches_the_paper() -> None:
    cols = ingest.feature_columns()
    assert len(cols) == 105  # + vehicle_id and time_step = 107 columns
    assert len(ingest.COUNTERS) == 8 and sum(ingest.HISTOGRAMS.values()) == 97
    assert cols[:2] == ["171_0", "666_0"] and cols[-1] == "397_35"
    assert len(ingest.FILES) == 11 and all(len(s) == 64 for s in ingest.FILES.values())


@pytest.fixture()
def readouts_csv(tmp_path):
    cols = ingest.feature_columns()
    rng = np.random.default_rng(0)
    rows = [(2, 20.4), (1, 5.0), (2, 3.2), (1, 1.0)]
    data = {"vehicle_id": [r[0] for r in rows], "time_step": [r[1] for r in rows]}
    for c in reversed(cols):  # the file's column order differs from ours
        data[c] = rng.integers(0, 1000, len(rows)).astype(float)
    data["171_0"] = [*data["171_0"][:1].tolist(), None, *data["171_0"][2:].tolist()]
    path = tmp_path / "readouts.csv"
    pl.DataFrame(data).write_csv(path)
    return path


def test_readouts_are_typed_sorted_and_valid(readouts_csv) -> None:
    df = ingest.read_readouts(readouts_csv)
    assert df.columns == ["vehicle_id", "time_step", *ingest.feature_columns()]
    assert df.select("vehicle_id", "time_step").rows() == [(1, 1.0), (1, 5.0), (2, 3.2), (2, 20.4)]
    assert df["171_0"].null_count() == 1
    readouts_schema(ingest.feature_columns()).validate(df)
    with pytest.raises(pandera.errors.SchemaError):
        readouts_schema(ingest.feature_columns()).validate(pl.concat([df, df.head(1)]))


def test_small_tables_follow_their_contracts(tmp_path) -> None:
    tte = tmp_path / "tte.csv"
    tte.write_text("vehicle_id,length_of_study_time_step,in_study_repair\n3,510.0,0\n0,281.8,1\n")
    TTE_SCHEMA.validate(ingest.read_table(tte))
    labels = tmp_path / "labels.csv"
    labels.write_text("vehicle_id,class_label\n10,0\n16,4\n")
    LABELS_SCHEMA.validate(ingest.read_table(labels))
    bad = tmp_path / "bad.csv"
    bad.write_text("vehicle_id,class_label\n10,5\n")
    with pytest.raises(pandera.errors.SchemaError):
        LABELS_SCHEMA.validate(ingest.read_table(bad))
    specs = tmp_path / "specs.csv"
    specs.write_text(
        "vehicle_id," + ",".join(ingest.SPECS) + "\n0," + ",".join(["Cat0"] * 8) + "\n"
    )
    SPECS_SCHEMA.validate(ingest.read_table(specs))
