"""Usage pools: what a comparison cell's floor is checked against (preprocessing step 8).

A word's pool in a field and year holds the usages its samples are drawn from: its drawn usages in
kept abstracts sampled for that field (one per abstract, agenda 4.3), less the junk gate's
exclusions and the usages the damage detector flags OCR-heavy, since the main measure leaves both
out (`docs/junk_gate.md`, the gate's results and the OCR check's revision). The OCR-heavy usages
are counted beside the pool, for the version of the measures reported with them.

A word has one source (agenda 4.8): the regular samples, or its own download when it has one. Its
pool counts the abstracts of that source alone, so a downloaded word's usages in the regular
samples are left out, and each row names the source it counts.

A work sampled for several fields is one record that lists them all, kept in the part of its
first field (agenda 2.5). Its usages count in every field it lists, and once in the rows of
``ALL_FIELDS``, which a comparison over the whole corpus adds up.
"""

from __future__ import annotations

from collections.abc import Mapping

import polars as pl

from interpretant.catalog.gap_report_tables import USAGE_POOLS_COLUMNS
from interpretant.catalog.parts import ALL_FIELDS, REGULAR_SOURCE
from interpretant.catalog.usage_damage import USAGE_KEY

_POOL_KEY = ["word", "source", "field", "decade", "year"]
# A pool usage: its key, its abstract's source, fields and year, and whether it is OCR-heavy
POOL_USAGE_COLUMNS = [*USAGE_KEY, "source", "fields", "decade", "year", "ocr_heavy"]
# The usages table's columns a sample keeps: the sentence's and the target's spans, and the
# traits the junk gate's checks left for inference read (`docs/junk_gate.md`)
SAMPLE_SPAN_COLUMNS = ["sentence_start", "sentence_end", "target_start", "target_end"]
SAMPLE_TRAIT_COLUMNS = [
    "capitalised", "role", "mention", "list_like", "sentence_word_count", "inside_name",
]  # fmt: skip
# A usage a sample may draw: a pool usage, whether the junk gate excludes it, its part, its spans
# and its traits
SAMPLE_USAGE_COLUMNS = [
    *POOL_USAGE_COLUMNS, "is_excluded_junk", "part", *SAMPLE_SPAN_COLUMNS, *SAMPLE_TRAIT_COLUMNS,
]  # fmt: skip


def find_part_pool_usages(
    usages: pl.DataFrame,
    abstracts: pl.DataFrame,
    exclusions: pl.DataFrame,
    damage: pl.DataFrame,
    *,
    part: str,
    download_sources: Mapping[str, str],
) -> pl.DataFrame:
    """One part's drawn usages outside the junk exclusions, one row each (``POOL_USAGE_COLUMNS``).

    ``usages`` has the usage key and ``drawn``; ``abstracts`` the work id, ``year``, ``decade``,
    ``fields``, ``source`` and ``dropped_reason``; ``exclusions`` a work id and a word per row;
    ``damage`` the usage key and ``ocr_heavy`` for every drawn usage. ``download_sources`` gives
    each downloaded word (its lemma) the source of its download; any other word's source is the
    regular samples. A usage is kept when its abstract is kept and its abstract's source is its
    word's. The OCR-heavy usages stay, flagged: the pool leaves them out, and counts them beside it.

    Raises:
        ValueError: if a usage outside the junk exclusions has no damage score.
    """
    kept = abstracts.filter(pl.col("dropped_reason").is_null()).select(
        "work_id", "year", "decade", "fields", "source"
    )
    word_source = pl.col("word").replace_strict(
        download_sources, default=REGULAR_SOURCE, return_dtype=pl.String
    )
    non_junk = (
        usages.filter("drawn")
        .select(USAGE_KEY)
        .join(kept, on="work_id", how="inner")
        .filter(pl.col("source") == word_source)
        .join(exclusions.select("work_id", "word"), on=["work_id", "word"], how="anti")
        .join(damage.select(*USAGE_KEY, "ocr_heavy"), on=USAGE_KEY, how="left")
    )
    missing = non_junk["ocr_heavy"].null_count()
    if missing:
        raise ValueError(
            f"{missing} usages of {part} outside the junk exclusions have no damage score"
        )
    return non_junk.select(POOL_USAGE_COLUMNS)


def find_part_sample_usages(
    usages: pl.DataFrame,
    abstracts: pl.DataFrame,
    exclusions: pl.DataFrame,
    damage: pl.DataFrame,
    *,
    part: str,
    download_sources: Mapping[str, str],
) -> pl.DataFrame:
    """One part's drawn usages a sample may draw, one row each (``SAMPLE_USAGE_COLUMNS``).

    The usages of ``find_part_pool_usages`` (its inputs, with the usages' spans and traits beside
    the usage key and ``drawn``), plus the junk gate's exclusions, kept and flagged
    (``is_excluded_junk``) rather than left out: the samples drawn with every usage need them. An
    excluded usage may have no damage score; its ``ocr_heavy`` is then null.

    Raises:
        ValueError: if a usage outside the junk exclusions has no damage score.
    """
    kept = abstracts.filter(pl.col("dropped_reason").is_null()).select(
        "work_id", "year", "decade", "fields", "source"
    )
    word_source = pl.col("word").replace_strict(
        download_sources, default=REGULAR_SOURCE, return_dtype=pl.String
    )
    excluded = (
        exclusions.select("work_id", "word")
        .unique()
        .with_columns(pl.lit(value=True).alias("is_excluded_junk"))
    )
    found = (
        usages.filter("drawn")
        .select(*USAGE_KEY, *SAMPLE_SPAN_COLUMNS, *SAMPLE_TRAIT_COLUMNS)
        .join(kept, on="work_id", how="inner")
        .filter(pl.col("source") == word_source)
        .join(excluded, on=["work_id", "word"], how="left")
        .join(damage.select(*USAGE_KEY, "ocr_heavy"), on=USAGE_KEY, how="left")
        .with_columns(pl.col("is_excluded_junk").fill_null(value=False), pl.lit(part).alias("part"))
    )
    missing = found.filter(~pl.col("is_excluded_junk") & pl.col("ocr_heavy").is_null()).height
    if missing:
        raise ValueError(
            f"{missing} usages of {part} outside the junk exclusions have no damage score"
        )
    return found.select(SAMPLE_USAGE_COLUMNS)


def count_part_usage_pools(
    usages: pl.DataFrame,
    abstracts: pl.DataFrame,
    exclusions: pl.DataFrame,
    damage: pl.DataFrame,
    *,
    part: str,
    download_sources: Mapping[str, str],
) -> pl.DataFrame:
    """What one part's works add to the pools per word, field and year (``USAGE_POOLS_COLUMNS``).

    The inputs are ``find_part_pool_usages``'s. A field's rows may come from several parts, so the
    caller adds the parts up (``sum_parts``).

    Raises:
        ValueError: if a usage outside the junk exclusions has no damage score.
    """
    non_junk = find_part_pool_usages(
        usages, abstracts, exclusions, damage, part=part, download_sources=download_sources
    )
    columns = [*_POOL_KEY, "ocr_heavy"]
    in_each_field = non_junk.explode("fields").rename({"fields": "field"}).select(columns)
    once = non_junk.with_columns(pl.lit(ALL_FIELDS).alias("field")).select(columns)
    return (
        pl.concat([in_each_field, once])
        .group_by(_POOL_KEY)
        .agg(
            (~pl.col("ocr_heavy")).sum().cast(pl.Int64).alias("pool"),
            pl.col("ocr_heavy").sum().cast(pl.Int64).alias("ocr_heavy"),
        )
        .select(USAGE_POOLS_COLUMNS.names())
        .cast(USAGE_POOLS_COLUMNS)
    )


def sum_parts(counted: list[pl.DataFrame]) -> pl.DataFrame:
    """The parts' counts added up per word, field and year, sorted (``USAGE_POOLS_COLUMNS``)."""
    return (
        pl.concat([pl.DataFrame(schema=USAGE_POOLS_COLUMNS), *counted])
        .group_by(_POOL_KEY)
        .agg(pl.col("pool").sum(), pl.col("ocr_heavy").sum())
        .sort("word", "field", "year")
        .select(USAGE_POOLS_COLUMNS.names())
    )


def read_sources(pools: pl.DataFrame) -> dict[str, str]:
    """Each word's source, from the pools' rows; a word with no row is not listed.

    Raises:
        ValueError: if a word's rows name two sources.
    """
    pairs = pools.select("word", "source").unique()
    if pairs["word"].is_duplicated().any():
        raise ValueError("a word's usage pools come from two sources")
    return dict(pairs.iter_rows())


def sum_by_decade(pools: pl.DataFrame) -> pl.DataFrame:
    """The usage pools per word, field and decade: the years of each decade added up."""
    return (
        pools.group_by("word", "field", "decade")
        .agg(pl.col("pool").sum(), pl.col("ocr_heavy").sum())
        .sort("word", "field", "decade")
    )
