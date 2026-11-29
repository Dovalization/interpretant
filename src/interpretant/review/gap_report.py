"""The gap report (decision agenda 4.8; docs/preprocessing_phase.md, step 8).

Each comparison cell (a comparison and one of its two decades) against the floor: its usage pool,
the OCR-heavy usages left out of the pool, how far the pool falls short, and
OpenAlex's total of works holding the word when it was fetched. The yearly words' usages are
counted per year. A comparison appears by its id, which names a held-out word only by its sealed
name, so the report never shows one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import polars as pl

from interpretant.catalog.comparisons import Comparison, Purpose
from interpretant.catalog.gap_report_tables import GAP_REPORT_CELLS_COLUMNS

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
    comparisons: Sequence[Comparison], counts: DecadeCounts, totals: Totals, *, floor: int
) -> pl.DataFrame:
    """One row per comparison cell (``GAP_REPORT_CELLS_COLUMNS``), in the comparisons' order."""
    rows = []
    for comparison in comparisons:
        for period, decade in (("early", comparison.early), ("late", comparison.late)):
            pool, ocr_heavy = counts.get((comparison.target, comparison.field, decade), (0, 0))
            rows.append(
                (
                    comparison.comparison,
                    comparison.purpose,
                    comparison.field,
                    period,
                    decade,
                    pool,
                    ocr_heavy,
                    max(0, floor - pool),
                    totals.get((comparison.comparison, decade)),
                )
            )
    return pl.DataFrame(rows, schema=GAP_REPORT_CELLS_COLUMNS, orient="row")


def summarize_gaps(cells: pl.DataFrame, *, floor: int, n_per_period: int) -> dict[str, Any]:
    """The report's counts by purpose: comparisons, cells under the floor, and their ids."""
    by_purpose: dict[str, dict[str, Any]] = {}
    for purpose in PURPOSE_ORDER:
        rows = cells.filter(pl.col("purpose") == purpose)
        if rows.is_empty():
            continue
        short = rows.filter(pl.col("short_by") > 0)
        by_purpose[purpose] = {
            "comparisons": rows["comparison"].n_unique(),
            "cells_under_floor": short.height,
            "comparisons_under_floor": sorted(set(short["comparison"])),
        }
    return {
        "floor": floor,
        "n_per_period": n_per_period,
        "comparisons": cells["comparison"].n_unique(),
        "cells_under_floor": int((cells["short_by"] > 0).sum()),
        "by_purpose": by_purpose,
    }


def render_gap_page(
    cells: pl.DataFrame, yearly: pl.DataFrame, *, floor: int, n_per_period: int
) -> str:
    """The report as a page: a table per purpose, then the yearly words' counts.

    ``yearly`` holds the yearly words' pools per year (word, field, year, pool).
    """
    summary = summarize_gaps(cells, floor=floor, n_per_period=n_per_period)
    lines = [
        "# The gap report",
        "",
        f"Each comparison cell's usage pool against the floor of {floor}; every comparison draws "
        f"{n_per_period} usages per period from its pools. A pool holds the drawn usages of kept "
        "regular abstracts, less the junk gate's exclusions and the OCR-heavy usages, which the "
        "main measure leaves out; the OCR-heavy usages are counted beside it. Held-out "
        "comparisons appear by their sealed names.",
        "",
        f"**{summary['cells_under_floor']} of {cells.height} cells are under the floor.**",
    ]
    for purpose in PURPOSE_ORDER:
        rows = cells.filter(pl.col("purpose") == purpose)
        if rows.is_empty():
            continue
        lines += [
            "",
            f"## {purpose.replace('_', ' ').capitalize()}",
            "",
            "| Comparison | Period | Decade | Pool | OCR-heavy | Short by | OpenAlex total |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in rows.iter_rows(named=True):
            total = "" if row["openalex_total"] is None else f"{row['openalex_total']:,}"
            short = f"**{row['short_by']:,}**" if row["short_by"] else "0"
            lines.append(
                f"| {row['comparison']} | {row['period']} | {row['decade']}s | "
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
