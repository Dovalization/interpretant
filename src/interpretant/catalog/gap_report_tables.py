"""The gap report's tables (docs/preprocessing_phase.md, step 8; decision agenda 4.8).

- **The usage pools** (``usage_pools``): every word's pool per field and year, the usages its
  samples are drawn from, with the OCR-heavy usages left out of it counted beside it, written by
  ``count_usage_pools``. A word is its lemma. A work counts in every field it was sampled for;
  the rows whose field is ``all`` count each work once. ``source`` is the word's one source:
  ``regular``, or ``download:<token>`` for a downloaded word.
- **The word totals** (``word_totals``): OpenAlex's count of works whose abstract holds a word,
  per comparison period of one cell whose pool is under the comparison's n, one JSON file per
  fetch date (``fetch-word-totals``), registered with ``dvc add``. A word appears by its reported
  name.
- **The report** (``gap_report``, ``gap_report_cells``, ``gap_report_metrics``): each comparison
  period's pool against the comparison's n, with the source the pool comes from, as a page, a
  table and counts in git, written by ``report_gaps``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import polars as pl

from interpretant.catalog.config import CatalogConfig

USAGE_POOLS_COLUMNS = pl.Schema(
    {
        "word": pl.String(),
        "source": pl.String(),
        "field": pl.String(),
        "decade": pl.Int64(),
        "year": pl.Int64(),
        "pool": pl.Int64(),
        "ocr_heavy": pl.Int64(),
    }
)
WORD_TOTALS_COLUMNS = pl.Schema(
    {
        "comparison": pl.String(),
        "decade": pl.Int64(),
        "total": pl.Int64(),
        "fetched": pl.String(),
    }
)
GAP_REPORT_CELLS_COLUMNS = pl.Schema(
    {
        "comparison": pl.String(),
        "purpose": pl.String(),
        "source": pl.String(),
        "field": pl.String(),
        "period": pl.String(),
        "decades": pl.String(),
        "n": pl.Int64(),
        "pool": pl.Int64(),
        "ocr_heavy": pl.Int64(),
        "short_by": pl.Int64(),
        "openalex_total": pl.Int64(),
    }
)
_WORD_TOTALS_SUFFIX = ".json"


def save_usage_pools(catalog: CatalogConfig, pools: pl.DataFrame) -> Path:
    """Write the usage pools, replacing the file.

    Raises:
        ValueError: if the columns are not the table's (``USAGE_POOLS_COLUMNS``).
    """
    return _save_table(catalog.usage_pools.path, pools, USAGE_POOLS_COLUMNS)


def load_usage_pools(catalog: CatalogConfig) -> pl.DataFrame:
    """The usage pools.

    Raises:
        FileNotFoundError: if ``count_usage_pools`` has not written them.
        ValueError: if the columns are not the table's.
    """
    path = catalog.usage_pools.path
    if not path.exists():
        raise FileNotFoundError(f"no usage pools at {path}: run count-usage-pools first")
    pools = pl.read_parquet(path)
    _check_columns(pools, USAGE_POOLS_COLUMNS, path)
    return pools


def save_word_totals(
    catalog: CatalogConfig, fetched: str, totals: Sequence[Mapping[str, Any]]
) -> Path:
    """Write one fetch's totals as ``<date>.json`` under the folder, replacing a file of that date.

    Each total is a comparison id, a decade, OpenAlex's count and the fetch date.
    """
    folder = catalog.word_totals.path
    folder.mkdir(parents=True, exist_ok=True)
    return _save_text(
        folder / f"{fetched}{_WORD_TOTALS_SUFFIX}", json.dumps(list(totals), indent=1) + "\n"
    )


def load_word_totals(catalog: CatalogConfig) -> pl.DataFrame:
    """Every fetch's totals, the latest fetch of each comparison cell kept; empty when none."""
    folder = catalog.word_totals.path
    files = sorted(folder.glob(f"*{_WORD_TOTALS_SUFFIX}")) if folder.exists() else []
    rows = [row for path in files for row in json.loads(path.read_text(encoding="utf-8"))]
    totals = pl.DataFrame(rows, schema=WORD_TOTALS_COLUMNS, orient="row")
    return (
        totals.sort("fetched")
        .unique(["comparison", "decade"], keep="last")
        .sort("comparison", "decade")
    )


def save_gap_report(
    catalog: CatalogConfig, cells: pl.DataFrame, page: str, metrics: Mapping[str, Any]
) -> None:
    """Write the report's table, its page and its metrics, each replacing its file.

    Raises:
        ValueError: if the table's columns are not ``GAP_REPORT_CELLS_COLUMNS``.
    """
    _save_table(catalog.gap_report_cells.path, cells, GAP_REPORT_CELLS_COLUMNS)
    _save_text(catalog.gap_report.path, page)
    _save_text(catalog.gap_report_metrics.path, json.dumps(metrics, indent=1) + "\n")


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
