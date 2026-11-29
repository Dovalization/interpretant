"""Usage pools: what a comparison cell's floor is checked against (preprocessing step 8).

A word's pool in a field and year holds the usages its samples are drawn from: its drawn usages in
kept regular abstracts of that field's part (one per abstract, agenda 4.3), less the junk gate's
exclusions and the usages the damage detector flags OCR-heavy, since the main measure leaves both
out (`docs/junk_gate.md`, the gate's results and the OCR check's revision). The OCR-heavy usages
are counted beside the pool, for the version of the measures reported with them.
"""

from __future__ import annotations

import polars as pl

from interpretant.catalog.gap_report_tables import USAGE_POOLS_COLUMNS
from interpretant.catalog.parts import REGULAR_SOURCE
from interpretant.catalog.usage_damage import USAGE_KEY


def count_part_usage_pools(
    usages: pl.DataFrame,
    abstracts: pl.DataFrame,
    exclusions: pl.DataFrame,
    damage: pl.DataFrame,
    *,
    field: str,
) -> pl.DataFrame:
    """One part's usage pools per word and year (``USAGE_POOLS_COLUMNS``).

    ``usages`` has the usage key and ``drawn``; ``abstracts`` the work id, ``year``, ``decade``,
    ``source`` and ``dropped_reason``; ``exclusions`` a work id and a word per row; ``damage`` the
    usage key and ``ocr_heavy`` for every drawn usage.

    Raises:
        ValueError: if a usage outside the junk exclusions has no damage score.
    """
    kept = abstracts.filter(
        pl.col("dropped_reason").is_null() & (pl.col("source") == REGULAR_SOURCE)
    ).select("work_id", "year", "decade")
    non_junk = (
        usages.filter("drawn")
        .select(USAGE_KEY)
        .join(kept, on="work_id", how="inner")
        .join(exclusions.select("work_id", "word"), on=["work_id", "word"], how="anti")
        .join(damage.select(*USAGE_KEY, "ocr_heavy"), on=USAGE_KEY, how="left")
    )
    missing = non_junk["ocr_heavy"].null_count()
    if missing:
        raise ValueError(
            f"{missing} usages of {field} outside the junk exclusions have no damage score"
        )
    counted = non_junk.group_by("word", "decade", "year").agg(
        (~pl.col("ocr_heavy")).sum().cast(pl.Int64).alias("pool"),
        pl.col("ocr_heavy").sum().cast(pl.Int64).alias("ocr_heavy"),
    )
    return counted.select(
        "word", pl.lit(field).alias("field"), "decade", "year", "pool", "ocr_heavy"
    ).cast(USAGE_POOLS_COLUMNS)


def sum_by_decade(pools: pl.DataFrame) -> pl.DataFrame:
    """The usage pools per word, field and decade: the years of each decade added up."""
    return (
        pools.group_by("word", "field", "decade")
        .agg(pl.col("pool").sum(), pl.col("ocr_heavy").sum())
        .sort("word", "field", "decade")
    )
