"""The gap report (`review/gap_report.py`, `pipelines/report_gaps.py`): cells, page and counts."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import polars as pl
import pytest

from interpretant.catalog.comparisons import COLUMNS, Comparison
from interpretant.catalog.config import CatalogConfig, read_catalog
from interpretant.catalog.gap_report_tables import (
    GAP_REPORT_CELLS_COLUMNS,
    USABLE_USAGES_COLUMNS,
    save_usable_usages,
    save_word_totals,
)
from interpretant.pipelines.params import CorpusSelection, ReportGapsSettings, YearlyWord
from interpretant.pipelines.report_gaps import report_gaps
from interpretant.review.gap_report import build_gap_cells, render_gap_page, summarize_gaps
from tests.junk_gate_records import SEALED, write_words

REPOSITORY = Path(__file__).resolve().parents[1]
CHANGE = Comparison(
    comparison="attention-ai-2010",
    target="attention",
    field="ai",
    early=2010,
    late=2020,
    purpose="documented_change",
    evidence="a source",
)
HELD_OUT = Comparison(
    comparison=f"{SEALED}-ai-1990",
    target="network",
    field="ai",
    early=1990,
    late=2000,
    purpose="held_out_change",
    evidence="arrival 2000",
)
COUNTS = {
    ("attention", "ai", 2010): (328, 30),
    ("attention", "ai", 2020): (886, 12),
    ("network", "ai", 1990): (700, 90),
}
SETTINGS = ReportGapsSettings(
    floor=500,
    n_per_period=500,
    candidate_cap=300,
    yearly_words=(YearlyWord(word="attention", field="ai"),),
)
CORPUS = CorpusSelection(fields=("ai", "psychology"), decades=(1990, 2000, 2010, 2020))


def test_each_comparison_cell_is_set_against_the_floor() -> None:
    cells = build_gap_cells(
        [CHANGE, HELD_OUT], COUNTS, {("attention-ai-2010", 2010): 4200}, floor=500
    )

    assert cells.schema == GAP_REPORT_CELLS_COLUMNS
    assert cells.select(
        "comparison", "period", "decade", "usable", "ocr_heavy", "short_by", "openalex_total"
    ).rows() == [
        ("attention-ai-2010", "early", 2010, 328, 30, 172, 4200),
        ("attention-ai-2010", "late", 2020, 886, 12, 0, None),
        (f"{SEALED}-ai-1990", "early", 1990, 700, 90, 0, None),
        (f"{SEALED}-ai-1990", "late", 2000, 0, 0, 500, None),
    ]


def test_the_summary_counts_the_cells_under_the_floor_by_purpose() -> None:
    cells = build_gap_cells([CHANGE, HELD_OUT], COUNTS, {}, floor=500)

    summary = summarize_gaps(cells, floor=500, n_per_period=500)

    assert summary["comparisons"] == 2
    assert summary["cells_under_floor"] == 2
    assert summary["by_purpose"]["documented_change"] == {
        "comparisons": 1,
        "cells_under_floor": 1,
        "comparisons_under_floor": ["attention-ai-2010"],
    }
    assert summary["by_purpose"]["held_out_change"]["comparisons_under_floor"] == [
        f"{SEALED}-ai-1990"
    ]


def test_the_page_names_held_out_comparisons_only_by_their_sealed_names() -> None:
    cells = build_gap_cells(
        [CHANGE, HELD_OUT], COUNTS, {("attention-ai-2010", 2010): 4200}, floor=500
    )
    yearly = pl.DataFrame(
        {
            "word": ["attention", "attention"],
            "field": ["ai", "ai"],
            "year": [2019, 2018],
            "usable": [40, 30],
        }
    )

    page = render_gap_page(cells, yearly, floor=500, n_per_period=500)

    assert "**2 of 4 cells are under the floor.**" in page
    assert "| attention-ai-2010 | early | 2010s | 328 | 30 | **172** | 4,200 |" in page
    assert f"| {SEALED}-ai-1990 | late | 2000s | 0 | 0 | **500** |  |" in page
    assert "network" not in page
    assert "- **attention** (ai): 2018: 30, 2019: 40" in page


@pytest.fixture
def catalog(tmp_path: Path) -> CatalogConfig:
    shutil.copy(REPOSITORY / "catalog.yaml", tmp_path / "catalog.yaml")
    catalog = read_catalog(tmp_path / "catalog.yaml")
    write_words(catalog)
    for path, comparison in (
        (catalog.comparisons.path, CHANGE),
        (catalog.held_out_comparisons.path, HELD_OUT),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        row = "\t".join(str(getattr(comparison, column)) for column in COLUMNS)
        path.write_text("\t".join(COLUMNS) + "\n" + row + "\n", encoding="utf-8")
    usable = pl.DataFrame(
        [
            ("attention", "ai", 2010, 2014, 200, 20),
            ("attention", "ai", 2010, 2017, 128, 10),
            ("attention", "ai", 2020, 2021, 886, 12),
            ("network", "ai", 1990, 1995, 700, 90),
            ("network", "ai", 2000, 2003, 650, 40),
        ],
        schema=USABLE_USAGES_COLUMNS,
        orient="row",
    )
    save_usable_usages(catalog, usable)
    save_word_totals(
        catalog,
        "2026-11-29",
        [
            {
                "comparison": "attention-ai-2010",
                "decade": 2010,
                "total": 4200,
                "fetched": "2026-11-29",
            }
        ],
    )
    return catalog


def test_the_stage_writes_the_table_the_page_and_the_counts(catalog: CatalogConfig) -> None:
    result = report_gaps(catalog, SETTINGS, CORPUS)

    assert (result.comparisons, result.cells, result.cells_under_floor) == (2, 4, 1)
    cells = pl.read_parquet(catalog.gap_report_cells.path)
    assert cells.filter(pl.col("short_by") > 0).select("comparison", "decade", "usable").rows() == [
        ("attention-ai-2010", 2010, 328)
    ]
    page = catalog.gap_report.path.read_text(encoding="utf-8")
    assert "- **attention** (ai): 2014: 200, 2017: 128, 2021: 886" in page
    assert "network" not in page
    metrics_text = catalog.gap_report_metrics.path.read_text(encoding="utf-8")
    assert json.loads(metrics_text)["cells_under_floor"] == 1
    assert "network" not in metrics_text
