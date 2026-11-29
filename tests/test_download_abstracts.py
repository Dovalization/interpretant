"""The word downloads (`corpus/word_downloads.py`, `pipelines/download_abstracts.py`).

A stand-in OpenAlex holds, for each filter, a total and as many works as asked for; it records
every request.
"""

from __future__ import annotations

import gzip
import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from interpretant.catalog.download_plans import DownloadRow
from interpretant.catalog.downloads import (
    DownloadRoots,
    download_metadata_path,
    list_download_cells,
    load_download_cell,
    save_download_cell,
)
from interpretant.catalog.raw import RawCell
from interpretant.catalog.words import Word
from interpretant.corpus.openalex import BudgetExhaustedError, cell_filter, period_filter
from interpretant.corpus.word_downloads import DOWNLOAD_SELECT, build_periods, fetch_word_cell
from interpretant.corpus.work_metadata import METADATA_FIELDS
from interpretant.pipelines.download_abstracts import DOWNLOAD_SEED, download_plan

SEALED = "held-out:0123456789ab"
WORDS = [
    Word(lemma="attention", pos=("NOUN",), match="lemma", held_out=False),
    Word(lemma="secret", pos=("NOUN",), match="lemma", held_out=True, sealed_name=SEALED),
]
FETCHED = date(2026, 11, 29)


def fake_work(number: int, year: int) -> dict[str, Any]:
    work: dict[str, Any] = dict.fromkeys(METADATA_FIELDS)
    return work | {
        "id": f"https://openalex.org/W{number}",
        "ids": {"openalex": f"https://openalex.org/W{number}"},
        "publication_year": year,
        "type": "article",
        "authorships": [{"author": {"id": "https://openalex.org/A1"}}],
        "abstract_inverted_index": {"We": [0], "study": [1], "attention.": [2]},
        "doi": f"https://doi.org/10.1/{number}",
    }


class StandIn:
    """Totals by filter; works numbered by filter so no two filters share a work."""

    def __init__(self, totals: dict[str, int], fail_on: str | None = None) -> None:
        self.totals = totals
        self.fail_on = fail_on
        self.requests: list[tuple[str, str, str]] = []
        self.numbers = {name: index * 10_000 for index, name in enumerate(totals)}

    def count(self, filters: str) -> int:
        if self.fail_on and self.fail_on in filters:
            raise BudgetExhaustedError("retry after 3600s")
        self.requests.append(("count", filters, ""))
        return self.totals.get(filters, 0)

    def _works(self, filters: str, how_many: int) -> list[dict[str, Any]]:
        year = int(filters.split("publication_year:")[1][:4])
        start = self.numbers[filters]
        return [fake_work(start + index, year) for index in range(how_many)]

    def sample_page(
        self, filters: str, sample: int, seed: int, page: int, select: str = ""
    ) -> list[dict[str, Any]]:
        self.requests.append(("sample", filters, select))
        assert seed == DOWNLOAD_SEED
        return self._works(filters, sample)[(page - 1) * 200 : page * 200]

    def cursor_page(
        self, filters: str, cursor: str, select: str = ""
    ) -> tuple[list[dict[str, Any]], str | None]:
        self.requests.append(("cursor", filters, select))
        return self._works(filters, self.totals[filters]), None


def search(base: str, lemma: str = "attention") -> str:
    return f"{base},abstract.search:{lemma}"


def test_a_decade_period_or_ten_year_periods() -> None:
    assert build_periods("ai", 2010, "decade") == [("2010", cell_filter("ai", 2010))]
    years = build_periods("ai", 2010, "year")
    assert [label for label, _ in years] == [str(year) for year in range(2010, 2020)]
    assert years[3][1] == period_filter("ai", 2013, 2013)


def test_a_period_is_sampled_or_taken_whole_and_metadata_comes_in_the_same_request() -> None:
    big, small = cell_filter("ai", 2010), cell_filter("ai", 2000)
    client = StandIn({search(big): 5_000, search(small): 120})

    fetch = fetch_word_cell(
        client,
        "attention",
        [("2010", big), ("2000", small)],
        sample=300,
        seed=DOWNLOAD_SEED,
        fetched=FETCHED,
    )

    assert [(p.period, p.total, p.asked, p.received, p.whole_set) for p in fetch.periods] == [
        ("2010", 5_000, 300, 300, False),
        ("2000", 120, 300, 120, True),
    ]
    assert len(fetch.works) == len(fetch.metadata) == 420
    assert fetch.works[0] == {
        "id": "https://openalex.org/W0",
        "year": 2010,
        "type": "article",
        "authors": ["https://openalex.org/A1"],
        "abstract": "We study attention.",
    }
    assert fetch.metadata[0]["fetched"] == "2026-11-29"
    assert set(fetch.metadata[0]) == {*METADATA_FIELDS, "fetched"}
    assert all(select == DOWNLOAD_SELECT for kind, _, select in client.requests if kind != "count")
    assert {"abstract_inverted_index", "referenced_works", "doi"} <= set(DOWNLOAD_SELECT.split(","))


def test_a_trial_caps_each_period() -> None:
    base = cell_filter("ai", 2010)
    fetch = fetch_word_cell(
        StandIn({search(base): 5_000}),
        "attention",
        [("2010", base)],
        sample=300,
        seed=DOWNLOAD_SEED,
        fetched=FETCHED,
        limit=50,
    )

    assert (fetch.periods[0].asked, len(fetch.works)) == (50, 50)


def plan_rows() -> list[DownloadRow]:
    return [
        DownloadRow(
            word="attention",
            field="ai",
            decade=2010,
            by="year",
            target_pool=100,
            sample=30,
            reason="yearly",
        ),
        DownloadRow(
            word="secret",
            field="ai",
            decade=2000,
            by="decade",
            target_pool=500,
            sample=200,
            reason="under the floor",
        ),
    ]


def totals() -> dict[str, int]:
    years = {search(period_filter("ai", year, year)): 40 for year in range(2010, 2020)}
    return years | {search(cell_filter("ai", 2000), "secret"): 500}


def test_a_plan_writes_each_cell_its_metadata_and_a_manifest(tmp_path: Path) -> None:
    roots = DownloadRoots(tmp_path / "raw", tmp_path / "metadata")

    result = download_plan(
        "2026-11-29", plan_rows(), WORDS, StandIn(totals()), roots, fetched=FETCHED
    )

    assert (result.written, result.already_written, result.works) == (2, 0, 10 * 30 + 200)
    assert list_download_cells(roots) == [
        RawCell("ai", 2000, "h-0123456789ab"),
        RawCell("ai", 2010, "attention"),
    ]
    attention = list(load_download_cell(roots, RawCell("ai", 2010, "attention")))
    assert len(attention) == 300
    assert sorted({work.year for work in attention}) == list(range(2010, 2020))
    metadata = download_metadata_path(roots, RawCell("ai", 2000, "h-0123456789ab"))
    with gzip.open(metadata, "rt", encoding="utf-8") as lines:
        assert sum(1 for _ in lines) == 200
    manifest = json.loads((roots.raw / "manifests" / "2026-11-29.json").read_text())
    assert manifest["seed"] == DOWNLOAD_SEED
    assert [cell["token"] for cell in manifest["cells"]] == ["attention", "h-0123456789ab"]
    assert len(manifest["cells"][0]["periods"]) == 10
    assert "secret" not in json.dumps(manifest)
    assert not any("secret" in str(path) for path in tmp_path.rglob("*"))


def test_written_cells_are_passed_over_so_a_stopped_run_resumes(tmp_path: Path) -> None:
    roots = DownloadRoots(tmp_path / "raw", tmp_path / "metadata")
    stopped = StandIn(totals(), fail_on="abstract.search:secret")

    first = download_plan("2026-11-29", plan_rows(), WORDS, stopped, roots, fetched=FETCHED)

    assert (first.written, first.budget_exhausted) == (1, True)
    client = StandIn(totals())
    second = download_plan(
        "2026-11-29", plan_rows(), WORDS, client, roots, fetched=date(2026, 11, 30)
    )
    assert (second.written, second.already_written, second.budget_exhausted) == (1, 1, False)
    assert all("secret" in filters for _, filters, _ in client.requests)
    # The manifest keeps the first run's cell beside the second's, each with its fetch date
    manifest = json.loads((roots.raw / "manifests" / "2026-11-29.json").read_text())
    assert [(cell["token"], cell["fetched"]) for cell in manifest["cells"]] == [
        ("attention", "2026-11-29"),
        ("h-0123456789ab", "2026-11-30"),
    ]
    assert (manifest["written"], manifest["already_written"]) == (1, 1)


def test_a_cell_removed_and_downloaded_again_replaces_its_record(tmp_path: Path) -> None:
    roots = DownloadRoots(tmp_path / "raw", tmp_path / "metadata")
    download_plan("2026-11-29", plan_rows(), WORDS, StandIn(totals()), roots, fetched=FETCHED)
    cell = RawCell("ai", 2010, "attention")
    (roots.raw / cell.relative_path).unlink()
    download_metadata_path(roots, cell).unlink()
    larger = [
        row.model_copy(update={"sample": 40}) if row.word == "attention" else row
        for row in plan_rows()
    ]

    again = download_plan(
        "2026-11-29", larger, WORDS, StandIn(totals()), roots, fetched=date(2026, 11, 30)
    )

    assert (again.written, again.already_written) == (1, 1)
    manifest = json.loads((roots.raw / "manifests" / "2026-11-29.json").read_text())
    assert [(cell["token"], cell["fetched"], cell["works"]) for cell in manifest["cells"]] == [
        ("attention", "2026-11-30", 400),
        ("h-0123456789ab", "2026-11-29", 200),
    ]
    # Each year holds 40 works: asking for 40 takes every one of them
    assert all(period["whole_set"] for period in manifest["cells"][0]["periods"])


def test_a_written_cell_is_never_overwritten(tmp_path: Path) -> None:
    roots = DownloadRoots(tmp_path / "raw", tmp_path / "metadata")
    cell = RawCell("ai", 2010, "attention")
    save_download_cell(roots, cell, [], [])

    with pytest.raises(FileExistsError, match="already written"):
        save_download_cell(roots, cell, [], [])
