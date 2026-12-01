"""The comparisons' samples (inference step I2; `docs/inference_phase.md`).

A comparison period's sample is the n usages of its pool with the smallest draw keys
(``build_draw_key`` of the seed, the work, the word and the content key; all of them when the pool
holds fewer). A usage's place in a sample never depends on the other usages or on row order, and a
larger n keeps every usage a smaller n drew. Each period gets two samples:

- **main**, drawn from the usages that are neither excluded by the junk gate nor OCR-heavy, the
  usages the main measure reads (`docs/junk_gate.md`, the gate's results and the OCR check's
  revision);
- **with_all**, drawn from every usage, which the checks left for inference (step I5) compare
  against it.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Literal

import polars as pl

from interpretant.catalog.parts import ALL_FIELDS
from interpretant.usages.identifiers import build_draw_key

Variant = Literal["main", "with_all"]
VARIANTS: tuple[Variant, ...] = ("main", "with_all")
SAMPLE_KEY = "sample_key"


def find_period_usages(
    usages: pl.DataFrame, *, word: str, field: str, decades: Collection[int]
) -> pl.DataFrame:
    """A comparison period's usages: the word's, in the period's decades and the field, each once.

    ``usages`` has the usage key, ``fields``, ``decade`` and ``part``, from parts sorted with the
    regular samples first; ``field`` is a field's code or ``all``. A usage that two parts hold is
    kept in its first part.
    """
    in_field = pl.lit(value=True) if field == ALL_FIELDS else pl.col("fields").list.contains(field)
    return usages.filter(
        (pl.col("word") == word) & pl.col("decade").is_in(decades) & in_field
    ).unique(["work_id", "word", "content_key"], keep="first", maintain_order=True)


def select_variant_pool(usages: pl.DataFrame, variant: Variant) -> pl.DataFrame:
    """The usages a variant draws from: for ``main``, those neither junk-excluded nor OCR-heavy."""
    if variant == "with_all":
        return usages
    return usages.filter(~pl.col("is_excluded_junk") & ~pl.col("ocr_heavy"))


def draw_sample(usages: pl.DataFrame, *, n: int, seed: int) -> pl.DataFrame:
    """The ``n`` usages with the smallest draw keys, all of them when there are fewer.

    The rows come back sorted by their key, in a ``sample_key`` column added to theirs.
    """
    keys = [
        build_draw_key(seed, work_id, word, content_key)
        for work_id, word, content_key in usages.select(
            "work_id", "word", "content_key"
        ).iter_rows()
    ]
    return (
        usages.with_columns(pl.Series(SAMPLE_KEY, keys, dtype=pl.String)).sort(SAMPLE_KEY).head(n)
    )
