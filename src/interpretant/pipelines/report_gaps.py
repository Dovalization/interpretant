"""The gap report (decision agenda 4.8; docs/preprocessing_phase.md, step 8).

Reads the comparisons (development and held-out), the usable usages and OpenAlex's word totals,
and writes each comparison cell against the floor (``review.gap_report``) as a table and a page,
with its counts by purpose in git. The yearly words' usages are reported per year.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from interpretant.catalog.comparisons import load_comparisons
from interpretant.catalog.config import CatalogConfig
from interpretant.catalog.gap_report_tables import (
    load_usable_usages,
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
from interpretant.usages.usable_usages import sum_by_decade


@dataclass(frozen=True)
class GapReportResult:
    """What the report holds: its comparisons, cells and cells under the floor."""

    comparisons: int
    cells: int
    cells_under_floor: int


def report_gaps(
    catalog: CatalogConfig,
    settings: ReportGapsSettings,
    corpus: CorpusSelection,
    *,
    progress: Progress = SILENT,
) -> GapReportResult:
    """Write the gap report.

    Raises:
        FileNotFoundError: if the held-out comparisons, the usable usages or a word table is
            missing.
        ValueError: if a comparison breaks a rule of the table.
    """
    progress.stage("reporting the gaps")
    comparisons = load_comparisons(
        catalog, load_words(catalog), fields=corpus.fields, decades=corpus.decades
    )
    usable = load_usable_usages(catalog)
    counts = {
        (word, field, decade): (count, ocr_heavy)
        for word, field, decade, count, ocr_heavy in sum_by_decade(usable).iter_rows()
    }
    totals = {
        (comparison, decade): total
        for comparison, decade, total, _ in load_word_totals(catalog).iter_rows()
    }
    cells = build_gap_cells(comparisons, counts, totals, floor=settings.floor)
    yearly_pairs = pl.DataFrame(
        [(yearly.word, yearly.field) for yearly in settings.yearly_words],
        schema={"word": pl.String(), "field": pl.String()},
        orient="row",
    )
    yearly = usable.join(yearly_pairs, on=["word", "field"], how="semi").select(
        "word", "field", "year", "usable"
    )
    summary = summarize_gaps(cells, floor=settings.floor, n_per_period=settings.n_per_period)
    page = render_gap_page(cells, yearly, floor=settings.floor, n_per_period=settings.n_per_period)
    save_gap_report(catalog, cells, page, summary)
    return GapReportResult(
        comparisons=summary["comparisons"],
        cells=cells.height,
        cells_under_floor=summary["cells_under_floor"],
    )
