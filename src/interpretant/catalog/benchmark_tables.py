"""Step I3's outputs (``docs/benchmark_measures.md``): a table and its summary in git.

- **The benchmark** (``benchmark_measures``, ``benchmark_measures_metrics``): each DWUG EN word's
  measures and gold scores, and each measure's agreement with the graded change.
- **The planted changes** (``planted_changes``, ``planted_changes_metrics``): every planted draw
  with every measure and its p-values, and the detection rates, the check and the stopping rule.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import polars as pl


def save_benchmark_outputs(
    table: pl.DataFrame, metrics: Mapping[str, Any], *, table_path: Path, metrics_path: Path
) -> None:
    """Write the table as parquet and the summary as JSON, each through a partial file.

    A value that is not a finite number (a correlation over constant values) is written as null.
    """
    table_path.parent.mkdir(parents=True, exist_ok=True)
    partial = table_path.with_name(f"{table_path.name}.partial")
    table.write_parquet(partial)
    partial.replace(table_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    partial = metrics_path.with_name(f"{metrics_path.name}.partial")
    partial.write_text(
        json.dumps(_finite_or_null(metrics), indent=1, allow_nan=False) + "\n", encoding="utf-8"
    )
    partial.replace(metrics_path)


def _finite_or_null(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _finite_or_null(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_finite_or_null(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value
