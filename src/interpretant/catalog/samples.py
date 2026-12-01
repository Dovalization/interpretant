"""The comparisons' samples (inference step I2; `docs/inference_phase.md`).

- **The samples** (``samples``): one row per usage drawn for a development comparison's period
  (``early`` or ``late``) in a variant (``main``, without the junk exclusions and the OCR-heavy
  usages, or ``with_all``), with its draw key, its part, decade and spans (which point into the
  abstracts table, whose text is not copied), whether the junk gate excludes it and whether it is
  OCR-heavy (null for an excluded usage the damage detector did not score), and the usages table's
  traits the junk gate's checks read. Written by ``draw_samples``.
- **The metrics** (``samples_metrics``): per comparison, period and variant, the pool drawn from
  and the usages drawn, in git.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import polars as pl

from interpretant.catalog.config import CatalogConfig

SAMPLES_COLUMNS = pl.Schema(
    {
        "comparison": pl.String(),
        "period": pl.String(),
        "variant": pl.String(),
        "sample_key": pl.String(),
        "word": pl.String(),
        "work_id": pl.String(),
        "content_key": pl.String(),
        "part": pl.String(),
        "decade": pl.Int64(),
        "sentence_start": pl.Int64(),
        "sentence_end": pl.Int64(),
        "target_start": pl.Int64(),
        "target_end": pl.Int64(),
        "is_excluded_junk": pl.Boolean(),
        "ocr_heavy": pl.Boolean(),
        "capitalised": pl.Boolean(),
        "role": pl.String(),
        "mention": pl.Boolean(),
        "list_like": pl.Boolean(),
        "sentence_word_count": pl.Int64(),
        "inside_name": pl.Boolean(),
    }
)
# What names a drawn usage within the table
_ROW_KEY = ["comparison", "period", "variant", "work_id", "word", "content_key"]
_PERIODS = ("early", "late")
_VARIANTS = ("main", "with_all")


def save_samples(catalog: CatalogConfig, samples: pl.DataFrame, metrics: Mapping[str, Any]) -> None:
    """Write the samples and their metrics, each replacing its file through a partial one.

    Raises:
        ValueError: if the table's columns are not ``SAMPLES_COLUMNS``, a period or variant is
            unknown, or a usage is drawn twice for one comparison period and variant; nothing is
            written.
    """
    path = catalog.samples.path
    _check_samples(samples, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".parquet.partial")
    samples.write_parquet(partial)
    partial.replace(path)
    metrics_path = catalog.samples_metrics.path
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    partial = metrics_path.with_name(f"{metrics_path.name}.partial")
    partial.write_text(json.dumps(metrics, indent=1) + "\n", encoding="utf-8")
    partial.replace(metrics_path)


def load_samples(catalog: CatalogConfig) -> pl.DataFrame:
    """The samples.

    Raises:
        FileNotFoundError: if ``draw_samples`` has not written them.
        ValueError: if the table breaks the checks ``save_samples`` makes.
    """
    path = catalog.samples.path
    if not path.exists():
        raise FileNotFoundError(f"no samples at {path}: run draw-samples first")
    samples = pl.read_parquet(path)
    _check_samples(samples, path)
    return samples


def _check_samples(samples: pl.DataFrame, path: Path) -> None:
    if samples.schema != SAMPLES_COLUMNS:
        raise ValueError(
            f"{path.name}: expected the columns {SAMPLES_COLUMNS}, got {samples.schema}"
        )
    if not samples["period"].is_in(_PERIODS).all():
        raise ValueError(f"{path.name}: a period is not one of {_PERIODS}")
    if not samples["variant"].is_in(_VARIANTS).all():
        raise ValueError(f"{path.name}: a variant is not one of {_VARIANTS}")
    if samples.select(_ROW_KEY).is_duplicated().any():
        raise ValueError(f"{path.name}: a usage is drawn twice for one period and variant")
