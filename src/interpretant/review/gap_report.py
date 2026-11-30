"""The gap report (decision agenda 4.8; docs/preprocessing_phase.md, step 8).

Each comparison period against the comparison's n, the usages it draws per period: the period's
usage pool over its decades, the OCR-heavy usages left out of the pool, how far the pool falls
short of n, and OpenAlex's total of works holding the word when the period is one cell and it was
fetched. Each pool comes from its word's one source, the regular samples or the word's download,
which the report names. The yearly words' usages are counted per year. A comparison appears by its
id, which names a held-out word only by its sealed name, so the report never shows one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import polars as pl

from interpretant.catalog.comparisons import Comparison, Purpose
from interpretant.catalog.gap_report_tables import GAP_REPORT_CELLS_COLUMNS
from interpretant.catalog.parts import REGULAR_SOURCE

# The pool and the OCR-heavy usages beside it by (lemma, field, decade)
DecadeCounts = Mapping[tuple[str, str, int], tuple[int, int]]
# OpenAlex's totals by (comparison id, decade)
Totals = Mapping[tuple[str, int], int]
PURPOSE_ORDER: tuple[Purpose, ...] = (
    "documented_change",
    "stable_check",
    "exploratory",
    "held_out_change",
    "held_out_stable",
)


def build_gap_cells(
    comparisons: Sequence[Comparison],
    counts: DecadeCounts,
    totals: Totals,
    *,
    fields: Sequence[str],
    sources: Mapping[str, str],
) -> pl.DataFrame:
    """One row per comparison period (``GAP_REPORT_CELLS_COLUMNS``), in the comparisons' order.

    ``fields`` are the corpus's, for the comparisons over all of them. ``sources`` gives each
    word (its lemma) the source its pools come from; a word with no pool counts as regular.
    """
    rows = []
    for comparison in comparisons:
        source = sources.get(comparison.target, REGULAR_SOURCE)
        for name, period in comparison.periods:
            in_cells = [
                counts.get((comparison.target, field, decade), (0, 0))
                for field, decade in comparison.pool_cells(period)
            ]
            pool = sum(pooled for pooled, _ in in_cells)
            # A total is one download cell's: a period over several cells has none
            one_cell = len(comparison.cells(period, fields)) == 1
            total = totals.get((comparison.comparison, period.first)) if one_cell else None
            rows.append(
                (
                    comparison.comparison,
                    comparison.purpose,
                    "regular" if source == REGULAR_SOURCE else "download",
                    comparison.field,
                    name,
                    str(period),
                    comparison.n,
                    pool,
                    sum(ocr_heavy for _, ocr_heavy in in_cells),
                    max(0, comparison.n - pool),
                    total,
                )
            )
    return pl.DataFrame(rows, schema=GAP_REPORT_CELLS_COLUMNS, orient="row")


def summarize_gaps(
    cells: pl.DataFrame, *, floor: int, held_out_floor: int, n_per_period: int
) -> dict[str, Any]:
    """The report's counts by purpose: comparisons, periods short of n, and their ids."""
    by_purpose: dict[str, dict[str, Any]] = {}
    for purpose in PURPOSE_ORDER:
        rows = cells.filter(pl.col("purpose") == purpose)
        if rows.is_empty():
            continue
        short = rows.filter(pl.col("short_by") > 0)
        by_purpose[purpose] = {
            "comparisons": rows["comparison"].n_unique(),
            "periods_short": short.height,
            "comparisons_short": sorted(set(short["comparison"])),
        }
    return {
        "floor": floor,
        "held_out_floor": held_out_floor,
        "n_per_period": n_per_period,
        "comparisons": cells["comparison"].n_unique(),
        "periods_short": int((cells["short_by"] > 0).sum()),
        "by_purpose": by_purpose,
    }


def render_gap_page(
    cells: pl.DataFrame,
    yearly: pl.DataFrame,
    *,
    floor: int,
    held_out_floor: int,
    n_per_period: int,
) -> str:
    """The report as a page: a table per purpose, then the yearly words' counts.

    ``yearly`` holds the yearly words' pools per year (word, field, year, pool).
    """
    summary = summarize_gaps(
        cells, floor=floor, held_out_floor=held_out_floor, n_per_period=n_per_period
    )
    lines = [
        "# The gap report",
        "",
        "Each comparison period's usage pool against the comparison's n, the usages it draws per "
        f"period: {floor} for a development comparison; for a held-out one the smaller period's "
        f"pool, at least {held_out_floor} and at most {n_per_period}. A pool holds the drawn "
        "usages of the kept abstracts of the word's source (the regular samples, or the word's "
        "download when it has one), less the junk gate's exclusions and the OCR-heavy usages, "
        "which the main measure leaves out; the OCR-heavy usages are counted beside it. "
        "A held-out comparison covers all fields, and appears by its sealed name.",
        "",
        f"**{summary['periods_short']} of {cells.height} periods are short of n.**",
    ]
    for purpose in PURPOSE_ORDER:
        rows = cells.filter(pl.col("purpose") == purpose)
        if rows.is_empty():
            continue
        lines += [
            "",
            f"## {purpose.replace('_', ' ').capitalize()}",
            "",
            "| Comparison | Source | Period | Decades | n | Pool | OCR-heavy | Short by | "
            "OpenAlex total |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for row in rows.iter_rows(named=True):
            total = "" if row["openalex_total"] is None else f"{row['openalex_total']:,}"
            short = f"**{row['short_by']:,}**" if row["short_by"] else "0"
            lines.append(
                f"| {row['comparison']} | {row['source']} | {row['period']} | {row['decades']} | "
                f"{row['n']:,} | "
                f"{row['pool']:,} | {row['ocr_heavy']:,} | {short} | {total} |"
            )
    if not yearly.is_empty():
        lines += ["", "## The yearly words", ""]
        for (word, field), years in yearly.sort("year").group_by(
            "word", "field", maintain_order=True
        ):
            counts = ", ".join(
                f"{year}: {pool:,}" for year, pool in years.select("year", "pool").iter_rows()
            )
            lines.append(f"- **{word}** ({field}): {counts}")
    return "\n".join(lines) + "\n"
