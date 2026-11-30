"""The gap report (`review/gap_report.py`, `pipelines/report_gaps.py`): rows, page and counts."""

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
    USAGE_POOLS_COLUMNS,
    save_usage_pools,
    save_word_totals,
)
from interpretant.pipelines.params import CorpusSelection, ReportGapsSettings, YearlyWord
from interpretant.pipelines.report_gaps import check_sizes, report_gaps
from interpretant.review.gap_report import build_gap_cells, render_gap_page, summarize_gaps
from tests.junk_gate_records import SEALED, write_words

REPOSITORY = Path(__file__).resolve().parents[1]
CHANGE = Comparison(
    comparison="attention-ai-2010",
    target="attention",
    field="ai",
    early=2010,
    late=2020,
    n=500,
    purpose="documented_change",
    evidence="a source",
)
# Over all fields: the 1990s and 2000s against the 2010s and 2020s
HELD_OUT = Comparison(
    comparison=f"{SEALED}-all-2000",
    target="network",
    field="all",
    early="1990-2000",
    late="2010-2020",
    n=120,
    purpose="held_out_change",
    evidence="arrival 2010",
)
COUNTS = {
    ("attention", "ai", 2010): (328, 30),
    ("attention", "ai", 2020): (886, 12),
    # Over all fields, each work once: a field's own rows are not added to them
    ("network", "all", 1990): (700, 90),
    ("network", "all", 2000): (50, 5),
    ("network", "all", 2010): (100, 3),
    ("network", "ai", 1990): (650, 80),
    ("network", "psychology", 1990): (120, 20),
}
SIZES = {"floor": 500, "held_out_floor": 50, "n_per_period": 500}
SETTINGS = ReportGapsSettings(
    floor=500,
    held_out_floor=50,
    n_per_period=500,
    candidate_cap=300,
    yearly_words=(YearlyWord(word="attention", field="ai"),),
)
CORPUS = CorpusSelection(fields=("ai", "psychology"), decades=(1990, 2000, 2010, 2020))


# *attention* is downloaded; the held-out word, with no row here, counts as regular
SOURCES = {"attention": "download:attention"}
# A total for the held-out comparison is never shown: its periods cover several cells
TOTALS = {("attention-ai-2010", 2010): 4200, (f"{SEALED}-all-2000", 1990): 999}


def test_each_period_is_summed_over_its_cells_and_set_against_n() -> None:
    cells = build_gap_cells(
        [CHANGE, HELD_OUT], COUNTS, TOTALS, fields=CORPUS.fields, sources=SOURCES
    )

    assert cells.schema == GAP_REPORT_CELLS_COLUMNS
    assert cells.drop("purpose", "field").rows() == [
        ("attention-ai-2010", "download", "early", "2010", 500, 328, 30, 172, 4200),
        ("attention-ai-2010", "download", "late", "2020", 500, 886, 12, 0, None),
        (f"{SEALED}-all-2000", "regular", "early", "1990-2000", 120, 750, 95, 0, None),
        (f"{SEALED}-all-2000", "regular", "late", "2010-2020", 120, 100, 3, 20, None),
    ]


def test_the_summary_counts_the_periods_short_of_n_by_purpose() -> None:
    cells = build_gap_cells([CHANGE, HELD_OUT], COUNTS, {}, fields=CORPUS.fields, sources=SOURCES)

    summary = summarize_gaps(cells, **SIZES)

    assert summary["comparisons"] == 2
    assert summary["periods_short"] == 2
    assert (summary["floor"], summary["held_out_floor"]) == (500, 50)
    assert summary["by_purpose"]["documented_change"] == {
        "comparisons": 1,
        "periods_short": 1,
        "comparisons_short": ["attention-ai-2010"],
    }
    assert summary["by_purpose"]["held_out_change"]["comparisons_short"] == [f"{SEALED}-all-2000"]


def test_the_page_names_held_out_comparisons_only_by_their_sealed_names() -> None:
    cells = build_gap_cells(
        [CHANGE, HELD_OUT], COUNTS, TOTALS, fields=CORPUS.fields, sources=SOURCES
    )
    yearly = pl.DataFrame(
        {
            "word": ["attention", "attention"],
            "field": ["ai", "ai"],
            "year": [2019, 2018],
            "pool": [40, 30],
        }
    )

    page = render_gap_page(cells, yearly, **SIZES)

    assert "**2 of 4 periods are short of n.**" in page
    assert (
        "| attention-ai-2010 | download | early | 2010 | 500 | 328 | 30 | **172** | 4,200 |" in page
    )
    assert f"| {SEALED}-all-2000 | regular | late | 2010-2020 | 120 | 100 | 3 | **20** |  |" in page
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
    pools = pl.DataFrame(
        [
            ("attention", "download:attention", "ai", 2010, 2014, 200, 20),
            ("attention", "download:attention", "ai", 2010, 2017, 128, 10),
            ("attention", "download:attention", "ai", 2020, 2021, 886, 12),
            ("network", "regular", "all", 1990, 1995, 700, 90),
            ("network", "regular", "all", 2000, 2003, 650, 40),
            ("network", "regular", "all", 2010, 2012, 130, 8),
            ("network", "regular", "ai", 1990, 1995, 700, 90),
        ],
        schema=USAGE_POOLS_COLUMNS,
        orient="row",
    )
    save_usage_pools(catalog, pools)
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

    assert (result.comparisons, result.periods, result.periods_short) == (2, 4, 1)
    cells = pl.read_parquet(catalog.gap_report_cells.path)
    assert cells.filter(pl.col("short_by") > 0).select("comparison", "decades", "pool").rows() == [
        ("attention-ai-2010", "2010", 328)
    ]
    held_out = cells.filter(pl.col("comparison") == f"{SEALED}-all-2000")
    assert held_out.select("decades", "pool").rows() == [("1990-2000", 1350), ("2010-2020", 130)]
    assert dict(cells.select("comparison", "source").unique().iter_rows()) == {
        "attention-ai-2010": "download",
        f"{SEALED}-all-2000": "regular",
    }
    page = catalog.gap_report.path.read_text(encoding="utf-8")
    assert "- **attention** (ai): 2014: 200, 2017: 128, 2021: 886" in page
    assert "network" not in page
    metrics_text = catalog.gap_report_metrics.path.read_text(encoding="utf-8")
    assert json.loads(metrics_text)["periods_short"] == 1
    assert "network" not in metrics_text


def test_an_n_outside_its_floor_and_the_cap_is_refused() -> None:
    check_sizes([CHANGE, HELD_OUT], SETTINGS)

    with pytest.raises(ValueError, match="attention-ai-2010: n is 300, outside 500 to 500"):
        check_sizes([CHANGE.model_copy(update={"n": 300})], SETTINGS)
    with pytest.raises(ValueError, match="n is 40, outside 50 to 500"):
        check_sizes([HELD_OUT.model_copy(update={"n": 40})], SETTINGS)
    with pytest.raises(ValueError, match="n is 600, outside 50 to 500"):
        check_sizes([HELD_OUT.model_copy(update={"n": 600})], SETTINGS)
