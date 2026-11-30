"""The junk gate's outputs (`docs/junk_gate.md`, "Storage"): its stage's and its scorer's tables.

- **The records' calls** (``junk_scores``): one row per record behind a drawn usage, with the two
  decision models' probabilities that it is not its own prose (the confirming model's null where
  it did not score the record), the call, and the fold that held it out (L's records only; every
  other record is called by the cut-offs set on all of L).
- **The usages' OCR scores** (``usage_ocr_scores``): one row per drawn usage, with the share of
  its sentence's words that are unknown (null under the minimum) and how many words were read.
- **The cells** (``junk_cells``): one row per word (its lemma) and decade, with the screen's
  counts, rate, tail probability and flag; the draws read three of its columns
  (``catalog.junk_gate.load_junk_cells``).
- **The metrics** (``junk_gate_metrics``): the gate's figures, tracked by git, so a word appears by
  its reported name only.
- **The exclusions** (``junk_exclusions``): the drawn usages the measures leave out, a work and a
  word (its lemma) per row, written by the gate's scorer (``scripts/review/score_junk_gate.py``).
- **The downloads' calls and cells** (``download_junk_scores``, ``download_junk_cells``): the
  records' calls and the cells again, for the word downloads of step 8 (the amendment of
  2026-11-29). A cell is a downloaded word in a decade over that word's download cells, screened
  against the regular samples' decade rate.
- **A top-up's exclusions** (``junk_exclusions_topups``): the exclusions a top-up adds for its
  downloads, one file per top-up, written by the gate's scorer.

The stage, ``build_junk_gate``, writes all but the exclusions.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import polars as pl

from interpretant.catalog.config import CatalogConfig
from interpretant.catalog.parts import part_path

JUNK_SCORES_COLUMNS = pl.Schema(
    {
        "work_id": pl.String(),
        "screen_probability": pl.Float64(),
        "confirm_probability": pl.Float64(),
        "predicted_junk": pl.Boolean(),
        "fold": pl.Int64(),
    }
)
USAGE_OCR_SCORES_COLUMNS = pl.Schema(
    {
        "work_id": pl.String(),
        "word": pl.String(),
        "content_key": pl.String(),
        "ocr_unknown_share": pl.Float64(),
        "ocr_words": pl.Int64(),
    }
)
JUNK_EXCLUSIONS_COLUMNS = pl.Schema({"work_id": pl.String(), "word": pl.String()})
JUNK_CELLS_TABLE_COLUMNS = pl.Schema(
    {
        "word": pl.String(),
        "decade": pl.Int64(),
        "drawn": pl.Int64(),
        "predicted_junk": pl.Int64(),
        "decade_rate": pl.Float64(),
        "tail_probability": pl.Float64(),
        "flagged": pl.Boolean(),
        "gated": pl.Boolean(),
    }
)


def save_junk_scores(catalog: CatalogConfig, scores: pl.DataFrame) -> Path:
    """Write the records' scores, replacing the file.

    Raises:
        ValueError: if the columns are not the table's (``JUNK_SCORES_COLUMNS``).
    """
    return _save_table(catalog.junk_scores.path, scores, JUNK_SCORES_COLUMNS)


def load_junk_scores(catalog: CatalogConfig) -> pl.DataFrame:
    """The records' scores, calls and folds.

    Raises:
        FileNotFoundError: if the gate's stage has not run.
        ValueError: if the columns are not the table's.
    """
    path = catalog.junk_scores.path
    if not path.exists():
        raise FileNotFoundError(f"no records' scores at {path}: build-junk-gate writes them")
    scores = pl.read_parquet(path)
    _check_columns(scores, JUNK_SCORES_COLUMNS, path)
    return scores


def save_usage_ocr_scores(catalog: CatalogConfig, scores: pl.DataFrame) -> Path:
    """Write the drawn usages' OCR scores, replacing the file.

    Raises:
        ValueError: if the columns are not the table's (``USAGE_OCR_SCORES_COLUMNS``).
    """
    return _save_table(catalog.usage_ocr_scores.path, scores, USAGE_OCR_SCORES_COLUMNS)


def save_junk_cells(catalog: CatalogConfig, cells: pl.DataFrame) -> Path:
    """Write the cells, replacing the file.

    Raises:
        ValueError: if the columns are not the table's (``JUNK_CELLS_TABLE_COLUMNS``).
    """
    return _save_table(catalog.junk_cells.path, cells, JUNK_CELLS_TABLE_COLUMNS)


def save_download_junk_scores(catalog: CatalogConfig, scores: pl.DataFrame) -> Path:
    """Write the download records' scores and calls, replacing the file.

    Raises:
        ValueError: if the columns are not the records' table's (``JUNK_SCORES_COLUMNS``).
    """
    return _save_table(catalog.download_junk_scores.path, scores, JUNK_SCORES_COLUMNS)


def load_download_junk_scores(catalog: CatalogConfig) -> pl.DataFrame:
    """The download records' scores and calls.

    Raises:
        FileNotFoundError: if the gate's stage has not written them.
        ValueError: if the columns are not the records' table's.
    """
    path = catalog.download_junk_scores.path
    if not path.exists():
        raise FileNotFoundError(f"no download records' scores at {path}: run build-junk-gate")
    scores = pl.read_parquet(path)
    _check_columns(scores, JUNK_SCORES_COLUMNS, path)
    return scores


def save_download_junk_cells(catalog: CatalogConfig, cells: pl.DataFrame) -> Path:
    """Write the downloads' cells, replacing the file.

    Raises:
        ValueError: if the columns are not the cells' table's (``JUNK_CELLS_TABLE_COLUMNS``).
    """
    return _save_table(catalog.download_junk_cells.path, cells, JUNK_CELLS_TABLE_COLUMNS)


def load_download_junk_cells(catalog: CatalogConfig) -> pl.DataFrame:
    """The downloads' cells: each downloaded word (its lemma) and decade, with the screen's flag.

    Raises:
        FileNotFoundError: if the gate's stage has not written them.
        ValueError: if the columns are not the cells' table's.
    """
    path = catalog.download_junk_cells.path
    if not path.exists():
        raise FileNotFoundError(f"no download cells at {path}: run build-junk-gate")
    cells = pl.read_parquet(path)
    _check_columns(cells, JUNK_CELLS_TABLE_COLUMNS, path)
    return cells


def load_junk_exclusions(catalog: CatalogConfig) -> pl.DataFrame:
    """The exclusions, the gate's and every top-up's: a work and a word (its lemma) per row.

    Raises:
        FileNotFoundError: if the gate's scorer has not written them (or DVC has not pulled them).
        ValueError: if a file's columns are not a work id and a word.
    """
    path = catalog.junk_exclusions.path
    if not path.exists():
        raise FileNotFoundError(f"no junk exclusions at {path}: pull them with DVC")
    tables = []
    for file in [path, *list_junk_exclusions_topups(catalog)]:
        table = pl.read_parquet(file)
        _check_columns(table, JUNK_EXCLUSIONS_COLUMNS, file)
        tables.append(table)
    return pl.concat(tables).unique().sort("work_id", "word")


def list_junk_exclusions_topups(catalog: CatalogConfig) -> list[Path]:
    """The top-ups' exclusions files, sorted; none before a top-up is scored."""
    return sorted(catalog.junk_exclusions_topups.path.glob("*.parquet"))


def save_junk_exclusions(catalog: CatalogConfig, exclusions: pl.DataFrame) -> Path:
    """Write the exclusions, replacing the file.

    Raises:
        ValueError: if the columns are not a work id and a word (``JUNK_EXCLUSIONS_COLUMNS``).
    """
    return _save_table(catalog.junk_exclusions.path, exclusions, JUNK_EXCLUSIONS_COLUMNS)


def save_junk_exclusions_topup(catalog: CatalogConfig, name: str, exclusions: pl.DataFrame) -> Path:
    """Write the exclusions of the top-up ``name`` (its draw's folder name) as its own file.

    Raises:
        ValueError: if the name is not safe as a file name, or the columns are not a work id and
            a word (``JUNK_EXCLUSIONS_COLUMNS``).
        FileExistsError: if the top-up's exclusions are already written.
    """
    path = part_path(catalog.junk_exclusions_topups.path, name, ".parquet")
    if path.exists():
        raise FileExistsError(f"{path} exists: the top-up's exclusions are written once")
    return _save_table(path, exclusions, JUNK_EXCLUSIONS_COLUMNS)


def save_junk_gate_metrics(catalog: CatalogConfig, metrics: Mapping[str, Any]) -> Path:
    """Write the gate's metrics as indented JSON, replacing the file."""
    return _save_text(catalog.junk_gate_metrics.path, json.dumps(metrics, indent=1) + "\n")


def _save_table(path: Path, table: pl.DataFrame, columns: pl.Schema) -> Path:
    """Check the table's columns and write it whole, through a partial file."""
    _check_columns(table, columns, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".parquet.partial")
    table.write_parquet(partial)
    partial.replace(path)
    return path


def _save_text(path: Path, text: str) -> Path:
    """Write the text whole, through a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial")
    partial.write_text(text, encoding="utf-8")
    partial.replace(path)
    return path


def _check_columns(table: pl.DataFrame, columns: pl.Schema, path: Path) -> None:
    if table.schema != columns:
        raise ValueError(f"{path.name}: expected the columns {columns}, got {table.schema}")
