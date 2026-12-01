"""The coverage counts (`pipelines/fetch_coverage_counts.py`): what is asked, and what is kept."""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path

import pytest

from interpretant.catalog.config import read_catalog
from interpretant.catalog.corpus_audit_tables import (
    COVERAGE_COUNTS_COLUMNS,
    load_coverage_counts,
    save_coverage_counts,
)
from interpretant.corpus.openalex import cell_filter, works_filter
from interpretant.pipelines.fetch_coverage_counts import (
    OPEN_ACCESS_GROUP,
    PUBLISHER_GROUP,
    RequestBudgetError,
    count_coverage_requests,
    fetch_coverage_counts,
)

REPOSITORY = Path(__file__).resolve().parents[1]
PUBLISHERS = [(f"Press {index}", 100 + index) for index in range(12)]


class FakeOpenAlex:
    """Counts every filter: 1,000 works, 700 with an abstract; twelve publishers; open access."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, str]] = []

    def count(self, filters: str) -> int:
        self.asked.append((filters, ""))
        return 700 if "has_abstract:true" in filters else 1000

    def count_groups(self, filters: str, group_by: str) -> Sequence[tuple[str, int]]:
        self.asked.append((filters, group_by))
        if group_by == PUBLISHER_GROUP:
            return PUBLISHERS
        return [("true", 300), ("false", 400)]


def test_the_works_filter_is_the_cells_filter_less_the_abstract() -> None:
    cell, works = set(cell_filter("ai", 2010).split(",")), set(works_filter("ai", 2010).split(","))

    assert cell - works == {"has_abstract:true"}
    assert works - cell == set()


def test_each_cell_is_counted_in_all_by_publisher_and_by_open_access() -> None:
    openalex = FakeOpenAlex()

    counts = fetch_coverage_counts(
        ["ai", "hci"],
        [2010],
        openalex.count,
        openalex.count_groups,
        fetched="2026-12-01",
        max_requests=100,
    )

    assert len(openalex.asked) == count_coverage_requests(["ai", "hci"], [2010]) == 12
    assert {filters for filters, _ in openalex.asked} == {
        works_filter("ai", 2010),
        cell_filter("ai", 2010),
        works_filter("hci", 2010),
        cell_filter("hci", 2010),
    }
    assert all(list(count) == COVERAGE_COUNTS_COLUMNS.names() for count in counts)
    ai = [count for count in counts if count["field"] == "ai"]
    totals = {count["measure"]: count["count"] for count in ai if count["group"] == "all"}
    assert totals == {"works": 1000, "with_abstract": 700}
    publishers = [
        count["key"]
        for count in ai
        if count["group"] == "publisher" and count["measure"] == "works"
    ]
    # The ten largest of twelve, largest first
    assert publishers == [f"Press {index}" for index in range(11, 1, -1)]
    open_access = {
        (count["measure"], count["key"]): count["count"]
        for count in ai
        if count["group"] == "open_access"
    }
    assert open_access == {
        ("works", "true"): 300,
        ("works", "false"): 400,
        ("with_abstract", "true"): 300,
        ("with_abstract", "false"): 400,
    }
    assert [group for _, group in openalex.asked].count(OPEN_ACCESS_GROUP) == 4


def test_a_fetch_over_its_request_budget_asks_nothing() -> None:
    openalex = FakeOpenAlex()

    with pytest.raises(RequestBudgetError, match="needs 12 requests, more than the 11 allowed"):
        fetch_coverage_counts(
            ["ai", "hci"],
            [2010],
            openalex.count,
            openalex.count_groups,
            fetched="2026-12-01",
            max_requests=11,
        )
    assert openalex.asked == []


def test_the_fetch_is_saved_by_date_and_the_latest_is_read(tmp_path: Path) -> None:
    shutil.copy(REPOSITORY / "catalog.yaml", tmp_path / "catalog.yaml")
    catalog = read_catalog(tmp_path / "catalog.yaml")
    assert load_coverage_counts(catalog).is_empty()
    openalex = FakeOpenAlex()
    for fetched in ("2026-12-01", "2026-11-30"):
        counts = fetch_coverage_counts(
            ["ai"],
            [2010],
            openalex.count,
            openalex.count_groups,
            fetched=fetched,
            max_requests=6,
        )
        save_coverage_counts(catalog, fetched, counts)

    loaded = load_coverage_counts(catalog)

    assert loaded.schema == COVERAGE_COUNTS_COLUMNS
    assert set(loaded["fetched"]) == {"2026-12-01"}
    assert loaded.height == len(counts)
