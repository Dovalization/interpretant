"""The corpus audit's tables (inference step I1; docs/corpus_audit.md).

- **The coverage counts** (``coverage_counts``): OpenAlex's counts of works under the corpus's own
  filters, per field and decade, with and without an abstract, in all and by publisher (the ten
  largest) and by open access; one JSON file per fetch date (``fetch-coverage-counts``),
  registered with ``dvc add``. The audit reads the latest file.
- **The audit** (``corpus_audit``, ``corpus_audit_page``, ``corpus_audit_metrics``): a folder of
  tables (each comparison period, each comparison, each download cell against its regular cell,
  the download cells' years and document types, the coverage counts read), a page, and the
  counts and the verdict on Track B's sample in git, written by ``audit_corpus``. A comparison
  appears by its id and a download by its token, neither of which names a held-out word.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import polars as pl

from interpretant.catalog.config import CatalogConfig

COVERAGE_COUNTS_COLUMNS = pl.Schema(
    {
        "field": pl.String(),
        "decade": pl.Int64(),
        # ``works`` (every work under the corpus's filters) or ``with_abstract``
        "measure": pl.String(),
        # ``all``, ``publisher`` or ``open_access``; ``key`` names the publisher or the flag
        "group": pl.String(),
        "key": pl.String(),
        "count": pl.Int64(),
        "fetched": pl.String(),
    }
)
AUDIT_PERIODS_COLUMNS = pl.Schema(
    {
        "comparison": pl.String(),
        "purpose": pl.String(),
        "field": pl.String(),
        "period": pl.String(),
        "decades": pl.String(),
        "pool": pl.Int64(),
        "journals": pl.Int64(),
        "no_journal_share": pl.Float64(),
        "top_five_share": pl.Float64(),
        "recut_pool": pl.Int64(),
        "at_home_share": pl.Float64(),
        "publishers": pl.Int64(),
        "open_access_share": pl.Float64(),
        "median_topic_score": pl.Float64(),
        "low_score_share": pl.Float64(),
        "abstract_share": pl.Float64(),
    }
)
AUDIT_COMPARISONS_COLUMNS = pl.Schema(
    {
        "comparison": pl.String(),
        "purpose": pl.String(),
        "field": pl.String(),
        "early_pool": pl.Int64(),
        "late_pool": pl.Int64(),
        "early_recut_pool": pl.Int64(),
        "late_recut_pool": pl.Int64(),
        "journal_divergence_bits": pl.Float64(),
        "publisher_divergence_bits": pl.Float64(),
        "at_home_difference": pl.Float64(),
        "abstract_share_difference": pl.Float64(),
        "is_measurable": pl.Boolean(),
        "keeps_sample": pl.Boolean(),
        "is_flagged_at_home": pl.Boolean(),
        "is_flagged_abstract_share": pl.Boolean(),
    }
)
AUDIT_DOWNLOADS_COLUMNS = pl.Schema(
    {
        "token": pl.String(),
        "field": pl.String(),
        "decade": pl.Int64(),
        "download_works": pl.Int64(),
        "regular_works": pl.Int64(),
        "shared_works": pl.Int64(),
        "journal_divergence_bits": pl.Float64(),
        "reference_divergence_bits": pl.Float64(),
        "download_at_home_share": pl.Float64(),
        "regular_at_home_share": pl.Float64(),
        "is_flagged": pl.Boolean(),
    }
)
AUDIT_DOWNLOAD_YEARS_COLUMNS = pl.Schema(
    {
        "token": pl.String(),
        "field": pl.String(),
        "decade": pl.Int64(),
        "year": pl.Int64(),
        "download_works": pl.Int64(),
        "regular_works": pl.Int64(),
    }
)
AUDIT_DOWNLOAD_TYPES_COLUMNS = pl.Schema(
    {
        "token": pl.String(),
        "field": pl.String(),
        "decade": pl.Int64(),
        "document_type": pl.String(),
        "download_works": pl.Int64(),
        "regular_works": pl.Int64(),
    }
)
# Each table of the audit's folder, by its file's name
AUDIT_TABLES: Mapping[str, pl.Schema] = {
    "periods": AUDIT_PERIODS_COLUMNS,
    "comparisons": AUDIT_COMPARISONS_COLUMNS,
    "downloads": AUDIT_DOWNLOADS_COLUMNS,
    "download_years": AUDIT_DOWNLOAD_YEARS_COLUMNS,
    "download_types": AUDIT_DOWNLOAD_TYPES_COLUMNS,
    "coverage": COVERAGE_COUNTS_COLUMNS,
}
_COVERAGE_SUFFIX = ".json"


def save_coverage_counts(
    catalog: CatalogConfig, fetched: str, counts: Sequence[Mapping[str, Any]]
) -> Path:
    """Write one fetch's counts as ``<date>.json`` under the folder, replacing a file of that date.

    Each count has the columns of ``COVERAGE_COUNTS_COLUMNS``.

    Raises:
        ValueError: if a count's keys are not those columns.
    """
    for count in counts:
        if list(count) != COVERAGE_COUNTS_COLUMNS.names():
            raise ValueError(
                f"a coverage count's keys are {list(count)}, not {COVERAGE_COUNTS_COLUMNS.names()}"
            )
    folder = catalog.coverage_counts.path
    folder.mkdir(parents=True, exist_ok=True)
    return _save_text(
        folder / f"{fetched}{_COVERAGE_SUFFIX}", json.dumps(list(counts), indent=1) + "\n"
    )


def load_coverage_counts(catalog: CatalogConfig) -> pl.DataFrame:
    """The latest fetch's counts (``COVERAGE_COUNTS_COLUMNS``); empty when there is no fetch."""
    folder = catalog.coverage_counts.path
    files = sorted(folder.glob(f"*{_COVERAGE_SUFFIX}")) if folder.exists() else []
    if not files:
        return pl.DataFrame(schema=COVERAGE_COUNTS_COLUMNS)
    rows = json.loads(files[-1].read_text(encoding="utf-8"))
    return pl.DataFrame(rows, schema=COVERAGE_COUNTS_COLUMNS, orient="row")


def save_corpus_audit(
    catalog: CatalogConfig,
    tables: Mapping[str, pl.DataFrame],
    page: str,
    metrics: Mapping[str, Any],
) -> None:
    """Write the audit's tables as ``<name>.parquet`` in its folder, its page and its metrics.

    Raises:
        ValueError: if the tables are not those of ``AUDIT_TABLES``, or a table's columns are
            not its own.
    """
    if set(tables) != set(AUDIT_TABLES):
        raise ValueError(f"the audit's tables are {sorted(AUDIT_TABLES)}, got {sorted(tables)}")
    folder = catalog.corpus_audit.path
    for name, columns in AUDIT_TABLES.items():
        _save_table(folder / f"{name}.parquet", tables[name], columns)
    _save_text(catalog.corpus_audit_page.path, page)
    _save_text(catalog.corpus_audit_metrics.path, json.dumps(metrics, indent=1) + "\n")


def _save_table(path: Path, table: pl.DataFrame, columns: pl.Schema) -> Path:
    """Check the table's columns and write it whole, through a partial file."""
    if table.schema != columns:
        raise ValueError(f"{path.name}: expected the columns {columns}, got {table.schema}")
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
