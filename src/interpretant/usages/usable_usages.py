"""Usable usages: what a comparison cell's floor is checked against (preprocessing step 8).

A word's usable usages in a field and year are its drawn usages in kept regular abstracts of that
field's part (one per abstract, agenda 4.3), less the junk gate's exclusions. The usages the
damage detector flags OCR-heavy are counted beside them: they leave the main measure only if
damage moves J at inference (`docs/junk_gate.md`, the OCR check's revision).
"""

from __future__ import annotations

import polars as pl

from interpretant.catalog.gap_report_tables import USABLE_USAGES_COLUMNS
from interpretant.catalog.usage_damage import USAGE_KEY

# A regular sample's abstracts (downloaded cells are another source, decision agenda 4.8)
REGULAR = "regular"


def count_part_usable_usages(
    usages: pl.DataFrame,
    abstracts: pl.DataFrame,
    exclusions: pl.DataFrame,
    damage: pl.DataFrame,
    *,
    field: str,
) -> pl.DataFrame:
    """One part's usable usages per word and year (``USABLE_USAGES_COLUMNS``).

    ``usages`` has the usage key and ``drawn``; ``abstracts`` the work id, ``year``, ``decade``,
    ``source`` and ``dropped_reason``; ``exclusions`` a work id and a word per row; ``damage`` the
    usage key and ``ocr_heavy`` for every drawn usage.

    Raises:
        ValueError: if a usable usage has no damage score.
    """
    kept = abstracts.filter(
        pl.col("dropped_reason").is_null() & (pl.col("source") == REGULAR)
    ).select("work_id", "year", "decade")
    usable = (
        usages.filter("drawn")
        .select(USAGE_KEY)
        .join(kept, on="work_id", how="inner")
        .join(exclusions.select("work_id", "word"), on=["work_id", "word"], how="anti")
        .join(damage.select(*USAGE_KEY, "ocr_heavy"), on=USAGE_KEY, how="left")
    )
    missing = usable["ocr_heavy"].null_count()
    if missing:
        raise ValueError(f"{missing} usable usages of {field} have no damage score")
    counted = usable.group_by("word", "decade", "year").agg(
        pl.len().cast(pl.Int64).alias("usable"),
        pl.col("ocr_heavy").sum().cast(pl.Int64).alias("ocr_heavy"),
    )
    return counted.select(
        "word", pl.lit(field).alias("field"), "decade", "year", "usable", "ocr_heavy"
    ).cast(USABLE_USAGES_COLUMNS)


def sum_by_decade(usable: pl.DataFrame) -> pl.DataFrame:
    """The usable usages per word, field and decade: the years of each decade added up."""
    return (
        usable.group_by("word", "field", "decade")
        .agg(pl.col("usable").sum(), pl.col("ocr_heavy").sum())
        .sort("word", "field", "decade")
    )
