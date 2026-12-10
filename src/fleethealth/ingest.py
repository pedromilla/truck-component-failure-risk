"""Download and read the SCANIA Component X dataset (SND, DOI 10.5878/bnh5-ka77, v3, CC BY 4.0).

Every file is pinned to the SHA-256 published on researchdata.se. Readouts are read lazily with
Polars (the train file is 1.14 GiB), validated and written to data/processed as Parquet.
"""

from __future__ import annotations

import logging
from pathlib import Path

import polars as pl

from fleethealth.config import PROCESSED, RAW
from fleethealth.io import download
from fleethealth.schemas import (
    LABELS_SCHEMA,
    SPECS_SCHEMA,
    TTE_SCHEMA,
    readouts_schema,
)

log = logging.getLogger(__name__)

BASE_URL = "https://api.researchdata.se/dataset/2024-34/3/file/"
FILES = {
    "data/train_operational_readouts.csv": "e01cb0bd87dfab4c9dbad215d51d81282fc0d413be96d6f819ea872fb7a3c715",
    "data/train_tte.csv": "d8c2379ed7c95a575dd869730b2b3b96d660317f49e57de300518ff3b08d53a5",
    "data/train_specifications.csv": "47cc9a67aee19d5e2ee8620fe8e467490b2125bacc7787ce781ce9f3c1f0c38f",
    "data/validation_operational_readouts.csv": "1e1597eec866588c2ad95eb923555ad719c64b3697d9140f9cec6809349809af",
    "data/validation_labels.csv": "ad876c95c3696f4cfca2d76212ad6bb3cac6b2d2950a4aeaf218ee8b1548d08c",
    "data/validation_specifications.csv": "a31e832846538dd7a1829108b69420d9377dcd05d6446d8ac1270a974fc58ae2",
    "data/test_operational_readouts.csv": "81f2709cd339e0ff561f5fd3188d7f431680e32400bd788814880d7759615ba1",
    "data/test_labels.csv": "60f923051d4ba1bef4c81166cf9e8ca01daf3b7a29c73016c6f48a23dcfa0223",
    "data/test_specifications.csv": "40ac8a111f6d5b416107ec1786f639766ecf1293a1c9c0c0dbf24f14c1c5d0e7",
    "documentation/2024_IDA_challenge_v2.pdf": "b4261fe713811c9f3c02fe95d01b56f756c181ebec7b1277df36f7fdaeffb87f",
    "documentation/Scania_Component_X.pdf": "b8450509bc4b11c6a47a70e56cc37b4aaf1a40e6ebcaeef67477c79691123610",
}
SPLITS = ("train", "validation", "test")
# Six histograms (bins) and eight counters, from the dataset paper.
HISTOGRAMS = {"167": 10, "272": 10, "291": 11, "158": 10, "459": 20, "397": 36}
COUNTERS = ("171_0", "666_0", "427_0", "837_0", "309_0", "835_0", "370_0", "100_0")
SPECS = tuple(f"Spec_{i}" for i in range(8))


def feature_columns() -> list[str]:
    """The 105 operational variables in a fixed order (counters, then histogram bins)."""
    bins = [f"{v}_{i}" for v, n in HISTOGRAMS.items() for i in range(n)]
    return [*COUNTERS, *bins]


def fetch(raw_dir: Path = RAW) -> dict[str, Path]:
    """Download every file (or reuse it when its checksum matches)."""
    return {
        rel: download(BASE_URL + rel, raw_dir / Path(rel).name, sha256=sha, timeout=1800)
        for rel, sha in FILES.items()
    }


def read_readouts(path: Path) -> pl.DataFrame:
    """Operational readouts: vehicle_id, time_step and the 105 variables, sorted."""
    columns = ["vehicle_id", "time_step", *feature_columns()]
    lf = pl.scan_csv(path, schema_overrides=dict.fromkeys(feature_columns(), pl.Float64))
    return (
        lf.select(
            pl.col("vehicle_id").cast(pl.Int32),
            pl.col("time_step").cast(pl.Float64),
            *feature_columns(),
        )
        .sort("vehicle_id", "time_step")
        .collect(engine="streaming")
        .select(columns)
    )


def read_table(path: Path) -> pl.DataFrame:
    """A small CSV (tte, labels or specifications) with vehicle_id as Int32."""
    return pl.read_csv(path).with_columns(pl.col("vehicle_id").cast(pl.Int32)).sort("vehicle_id")


def summarize(tables: dict[str, pl.DataFrame]) -> dict[str, object]:
    """Headline counts to compare with the dataset paper."""
    out = {}
    for split in SPLITS:
        r = tables[f"{split}_readouts"]
        out[split] = {"readouts": r.height, "vehicles": r["vehicle_id"].n_unique()}
    tte = tables["train_tte"]
    out["train"]["repairs"] = int(tte["in_study_repair"].sum())
    for split in ("validation", "test"):
        counts = tables[f"{split}_labels"]["class_label"].value_counts().sort("class_label")
        out[split]["classes"] = dict(counts.iter_rows())
    return out


def run(raw_dir: Path = RAW, processed_dir: Path = PROCESSED) -> dict[str, object]:
    """Download, read, validate and write the processed tables."""
    paths = {Path(rel).stem: p for rel, p in fetch(raw_dir).items()}
    tables = {}
    for split in SPLITS:
        readouts = read_readouts(paths[f"{split}_operational_readouts"])
        tables[f"{split}_readouts"] = readouts_schema(feature_columns()).validate(readouts)
        specs = read_table(paths[f"{split}_specifications"])
        tables[f"{split}_specs"] = SPECS_SCHEMA.validate(specs)
    tables["train_tte"] = TTE_SCHEMA.validate(read_table(paths["train_tte"]))
    for split in ("validation", "test"):
        tables[f"{split}_labels"] = LABELS_SCHEMA.validate(read_table(paths[f"{split}_labels"]))
    processed_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.write_parquet(processed_dir / f"{name}.parquet")
    summary = summarize(tables)
    log.info("processed: %s", summary)
    return summary
