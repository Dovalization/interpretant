"""The gap report (decision agenda 4.8; docs/preprocessing_phase.md, step 8).

Reads the comparisons (development and held-out), the usage pools and OpenAlex's word totals,
and writes each comparison period against the comparison's n (``review.gap_report``) as a table and
a page, with its counts by purpose in git. The yearly words' usages are reported per year.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import polars as pl

from interpretant.catalog.comparisons import Comparison, load_comparisons
from interpretant.catalog.config import CatalogConfig
from interpretant.catalog.gap_report_tables import (
    load_usage_pools,
    load_word_totals,
    save_gap_report,
)
from interpretant.catalog.words import load_words
from interpretant.pipelines.params import CorpusSelection, ReportGapsSettings
from interpretant.pipelines.progress import SILENT, Progress
from interpretant.review.gap_report import (
    build_gap_cells,
    render_gap_page,
    summarize_gaps,
)
from interpretant.usages.usage_pools import read_sources, sum_by_decade


@dataclass(frozen=True)
class GapReportResult:
    """What the report holds: its comparisons, their periods and the periods short of n."""

    comparisons: int
    periods: int
    periods_short: int


def check_sizes(comparisons: Sequence[Comparison], settings: ReportGapsSettings) -> None:
    """Refuse a comparison whose n is under its floor or over the cap (agenda 6.3).

    The floor is the development one or the held-out one, by the comparison's purpose.

    Raises:
        ValueError: naming the first such comparison, by its id.
    """
    for comparison in comparisons:
        floor = settings.held_out_floor if comparison.is_held_out else settings.floor
        if not floor <= comparison.n <= settings.n_per_period:
            raise ValueError(
                f"{comparison.comparison}: n is {comparison.n}, outside {floor} to "
                f"{settings.n_per_period}"
            )


def report_gaps(
    catalog: CatalogConfig,
    settings: ReportGapsSettings,
    corpus: CorpusSelection,
    *,
    progress: Progress = SILENT,
) -> GapReportResult:
    """Write the gap report.

    Raises:
        FileNotFoundError: if the held-out comparisons, the usage pools or a word table is
            missing.
        ValueError: if a comparison breaks a rule of the table, or its n is outside its floor and
            the cap.
    """
    progress.stage("reporting the gaps")
    comparisons = load_comparisons(
        catalog, load_words(catalog), fields=corpus.fields, decades=corpus.decades
    )
    check_sizes(comparisons, settings)
    pools = load_usage_pools(catalog)
    counts = {
        (word, field, decade): (pool, ocr_heavy)
        for word, field, decade, pool, ocr_heavy in sum_by_decade(pools).iter_rows()
    }
    totals = {
        (comparison, decade): total
        for comparison, decade, total, _ in load_word_totals(catalog).iter_rows()
    }
    cells = build_gap_cells(
        comparisons, counts, totals, fields=corpus.fields, sources=read_sources(pools)
    )
    yearly_pairs = pl.DataFrame(
        [(yearly.word, yearly.field) for yearly in settings.yearly_words],
        schema={"word": pl.String(), "field": pl.String()},
        orient="row",
    )
    yearly = pools.join(yearly_pairs, on=["word", "field"], how="semi").select(
        "word", "field", "year", "pool"
    )
    sizes = {
        "floor": settings.floor,
        "held_out_floor": settings.held_out_floor,
        "n_per_period": settings.n_per_period,
    }
    summary = summarize_gaps(cells, **sizes)
    save_gap_report(catalog, cells, render_gap_page(cells, yearly, **sizes), summary)
    return GapReportResult(
        comparisons=summary["comparisons"],
        periods=cells.height,
        periods_short=summary["periods_short"],
    )
