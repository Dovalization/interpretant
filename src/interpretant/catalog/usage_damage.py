"""The damage detector's scores of the drawn usages (`docs/junk_gate.md`, the OCR check's revision).

- **The decisions** (``usage_damage_decisions``): numbered parts, each one chunk of drawn usages
  with the decision model's probability that the usage's sentence is damaged, and a manifest of
  what those probabilities depend on. Parts are only ever added, so a stopped run resumes where it
  stopped.
- **The scores** (``usage_damage_scores``): every drawn usage's probability and whether it is
  OCR-heavy (at or above the cut set on L).
- **The metrics** (``damage_detector_metrics``): the detector against the judges' marks on L, and
  what the cut flags, with no word named.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandera.polars as pa
import polars as pl

from interpretant.catalog.config import CatalogConfig

# What names a drawn usage
USAGE_KEY = ["work_id", "word", "content_key"]
DAMAGE_DECISIONS_COLUMNS = pl.Schema(
    {
        "work_id": pl.String(),
        "word": pl.String(),
        "content_key": pl.String(),
        "probability": pl.Float64(),
    }
)
USAGE_DAMAGE_SCORES_COLUMNS = pl.Schema(
    {
        "work_id": pl.String(),
        "word": pl.String(),
        "content_key": pl.String(),
        "damage_probability": pl.Float64(),
        "ocr_heavy": pl.Boolean(),
    }
)
_PART_PREFIX = "part-"
_SUFFIX = ".parquet"
_MANIFEST = "manifest.json"

DAMAGE_DECISIONS_SCHEMA = pa.DataFrameSchema(
    {
        "work_id": pa.Column(
            DAMAGE_DECISIONS_COLUMNS["work_id"],
            checks=pa.Check.str_startswith("https://openalex.org/W"),
        ),
        "word": pa.Column(DAMAGE_DECISIONS_COLUMNS["word"]),
        "content_key": pa.Column(DAMAGE_DECISIONS_COLUMNS["content_key"]),
        "probability": pa.Column(
            DAMAGE_DECISIONS_COLUMNS["probability"], checks=pa.Check.in_range(0.0, 1.0)
        ),
    },
    unique=USAGE_KEY,
    strict=True,
    name="usage_damage_decisions",
    description="One row per drawn usage scored: the probability that its sentence is damaged.",
)


def default_root(catalog: CatalogConfig) -> Path:
    """The decisions' folder in the catalog."""
    return catalog.usage_damage_decisions.path


def save_damage_part(root: Path, scores: pl.DataFrame) -> Path:
    """Check one chunk's probabilities against the schema and add it as the next part.

    Raises:
        pandera.errors.SchemaError: if the rows break the schema; nothing is written.
    """
    validated: pl.DataFrame = DAMAGE_DECISIONS_SCHEMA.validate(scores)
    root.mkdir(parents=True, exist_ok=True)
    numbers = [int(path.stem.removeprefix(_PART_PREFIX)) for path in _parts(root)]
    target = root / f"{_PART_PREFIX}{max(numbers, default=-1) + 1:05d}{_SUFFIX}"
    staging = target.with_suffix(f"{_SUFFIX}.partial")
    validated.write_parquet(staging)
    staging.replace(target)
    return target


def load_damage_decisions(root: Path) -> pl.DataFrame:
    """Every part as one table, sorted by usage; empty when none is saved.

    Raises:
        ValueError: if two parts score the same usage.
    """
    parts = _parts(root)
    if not parts:
        return pl.DataFrame(schema=DAMAGE_DECISIONS_COLUMNS)
    scores = pl.read_parquet(parts, schema=DAMAGE_DECISIONS_COLUMNS).sort(USAGE_KEY)
    if scores.select(USAGE_KEY).is_duplicated().any():
        raise ValueError("two parts of the damage decisions score the same usage")
    return scores


def read_damage_manifest(root: Path) -> dict[str, Any]:
    """The decisions' manifest, empty when there is none yet."""
    path = root / _MANIFEST
    if not path.exists():
        return {}
    manifest: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return manifest


def write_damage_manifest(root: Path, manifest: Mapping[str, Any]) -> Path:
    """Write the decisions' manifest."""
    path = root / _MANIFEST
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return path


def save_usage_damage_scores(catalog: CatalogConfig, scores: pl.DataFrame) -> Path:
    """Write every drawn usage's probability and OCR-heavy flag, through a partial file.

    Raises:
        ValueError: if the table's columns are not the scores' columns.
    """
    path = catalog.usage_damage_scores.path
    if scores.schema != USAGE_DAMAGE_SCORES_COLUMNS:
        raise ValueError(
            f"{path.name}: expected the columns {USAGE_DAMAGE_SCORES_COLUMNS}, got {scores.schema}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(f"{_SUFFIX}.partial")
    scores.write_parquet(partial)
    partial.replace(path)
    return path


def load_usage_damage_scores(catalog: CatalogConfig) -> pl.DataFrame:
    """Every drawn usage's probability and OCR-heavy flag.

    Raises:
        FileNotFoundError: if the scores are not written yet.
    """
    path = catalog.usage_damage_scores.path
    if not path.exists():
        raise FileNotFoundError(f"no damage scores at {path}: run score-usage-damage first")
    return pl.read_parquet(path)


def save_damage_detector_metrics(catalog: CatalogConfig, metrics: Mapping[str, Any]) -> Path:
    """Write the detector's metrics as indented JSON, replacing the file through a partial one."""
    path = catalog.damage_detector_metrics.path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial")
    partial.write_text(json.dumps(metrics, indent=1) + "\n", encoding="utf-8")
    partial.replace(path)
    return path


def _parts(folder: Path) -> list[Path]:
    return sorted(folder.glob(f"{_PART_PREFIX}*{_SUFFIX}")) if folder.exists() else []
