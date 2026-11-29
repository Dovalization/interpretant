"""The word totals (`pipelines/fetch_word_totals.py`): which cells are asked, and how."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from interpretant.catalog.comparisons import Comparison
from interpretant.catalog.config import read_catalog
from interpretant.catalog.gap_report_tables import load_word_totals, save_word_totals
from interpretant.corpus.openalex import cell_filter
from interpretant.pipelines.fetch_word_totals import (
    TooManyRequestsError,
    build_word_filter,
    fetch_word_totals,
    find_short_cells,
)

REPOSITORY = Path(__file__).resolve().parents[1]
SEALED = "held-out:0123456789ab"
COMPARISONS = [
    Comparison(
        comparison="attention-ai-2010",
        target="attention",
        field="ai",
        early=2010,
        late=2020,
        n=500,
        purpose="documented_change",
        evidence="a source",
    ),
    Comparison(
        comparison=f"{SEALED}-psychology-1990",
        target="network",
        field="psychology",
        early=1990,
        late=2000,
        n=500,
        purpose="held_out_change",
        evidence="arrival 2000",
    ),
    # Over all fields and several decades: no period of it is one cell
    Comparison(
        comparison=f"{SEALED}-all-2000",
        target="network",
        field="all",
        early="1990-2000",
        late=2010,
        n=120,
        purpose="held_out_change",
        evidence="arrival 2010",
    ),
]
FIELDS = ["ai", "psychology"]
POOLS = {
    ("attention", "ai", 2010): 328,
    ("attention", "ai", 2020): 886,
    ("network", "psychology", 2000): 700,
}


def test_only_the_periods_of_one_cell_short_of_n_are_found() -> None:
    cells = find_short_cells(COMPARISONS, POOLS, fields=FIELDS)

    assert [(cell.comparison, cell.decade, cell.pool) for cell in cells] == [
        ("attention-ai-2010", 2010, 328),
        (f"{SEALED}-psychology-1990", 1990, 0),
    ]


def test_each_cell_is_asked_with_a_word_downloads_filter_under_its_comparison() -> None:
    asked: list[str] = []

    def count(filters: str) -> int:
        asked.append(filters)
        return 1234

    cells = find_short_cells(COMPARISONS, POOLS, fields=FIELDS)
    totals = fetch_word_totals(cells, count, fetched="2026-11-29", max_requests=10)

    assert asked == [
        f"{cell_filter('ai', 2010)},abstract.search:attention",
        f"{cell_filter('psychology', 1990)},abstract.search:network",
    ]
    assert totals == [
        {"comparison": "attention-ai-2010", "decade": 2010, "total": 1234, "fetched": "2026-11-29"},
        {
            "comparison": f"{SEALED}-psychology-1990",
            "decade": 1990,
            "total": 1234,
            "fetched": "2026-11-29",
        },
    ]
    assert all("network" not in str(total) for total in totals)
    assert build_word_filter("attention", "ai", 2010) == asked[0]


def test_more_cells_than_allowed_asks_nothing() -> None:
    asked: list[str] = []

    def count(filters: str) -> int:
        asked.append(filters)
        return 0

    cells = find_short_cells(COMPARISONS, POOLS, fields=FIELDS)

    with pytest.raises(TooManyRequestsError, match="2 cells are short of n"):
        fetch_word_totals(cells, count, fetched="2026-11-29", max_requests=1)
    assert asked == []


def test_the_latest_fetch_of_each_cell_is_kept(tmp_path: Path) -> None:
    shutil.copy(REPOSITORY / "catalog.yaml", tmp_path / "catalog.yaml")
    catalog = read_catalog(tmp_path / "catalog.yaml")
    assert load_word_totals(catalog).is_empty()
    save_word_totals(
        catalog,
        "2026-11-29",
        [
            {
                "comparison": "attention-ai-2010",
                "decade": 2010,
                "total": 100,
                "fetched": "2026-11-29",
            }
        ],
    )
    save_word_totals(
        catalog,
        "2026-12-01",
        [
            {
                "comparison": "attention-ai-2010",
                "decade": 2010,
                "total": 120,
                "fetched": "2026-12-01",
            }
        ],
    )

    totals = load_word_totals(catalog)

    assert totals.rows() == [("attention-ai-2010", 2010, 120, "2026-12-01")]
