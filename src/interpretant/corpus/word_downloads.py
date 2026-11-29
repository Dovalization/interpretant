"""Word downloads from OpenAlex (decision agenda 4.8; docs/preprocessing_phase.md, step 8).

A planned cell asks OpenAlex for the works of a field whose abstract holds the word (its stemmed
abstract search), per decade or per year. Each period takes a seeded sample of the planned size,
or every matching work when OpenAlex holds no more than that. The same requests ask for the work
metadata's fields (agenda 4.8: "later downloads ask for these fields in the download itself"), so
each work comes back with what the corpus rules and the linked-source lookups read.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal, Protocol

from interpretant.corpus.openalex import (
    MAX_SAMPLE,
    PAGE_SIZE,
    WORK_SELECT,
    cell_filter,
    period_filter,
    work_record,
)
from interpretant.corpus.work_metadata import METADATA_FIELDS

# The works' fields the raw cells need, then the metadata's, each once
DOWNLOAD_SELECT = ",".join(dict.fromkeys([*WORK_SELECT.split(","), *METADATA_FIELDS]))


class DownloadClient(Protocol):
    """What a download asks of OpenAlex (``corpus.openalex.OpenAlexClient``)."""

    def count(self, filters: str) -> int:
        """OpenAlex's count of the works matching the filters."""
        ...

    def sample_page(
        self, filters: str, sample: int, seed: int, page: int, select: str = ...
    ) -> list[dict[str, Any]]:
        """One page of a seeded sample of the matching works."""
        ...

    def cursor_page(
        self, filters: str, cursor: str, select: str = ...
    ) -> tuple[list[dict[str, Any]], str | None]:
        """One page of every matching work and the cursor for the next."""
        ...


@dataclass(frozen=True)
class PeriodFetch:
    """One period's request: its label (a decade or a year), OpenAlex's total and what came back."""

    period: str
    total: int
    asked: int
    received: int
    whole_set: bool


@dataclass(frozen=True)
class CellFetch:
    """A cell's works and metadata records, and what each period's request found."""

    works: list[dict[str, object]]
    metadata: list[dict[str, Any]]
    periods: list[PeriodFetch] = field(default_factory=list)


def build_periods(
    field_name: str, decade: int, by: Literal["decade", "year"]
) -> list[tuple[str, str]]:
    """Each period's label and filter: the decade, or each of its ten years."""
    if by == "decade":
        return [(str(decade), cell_filter(field_name, decade))]
    return [
        (str(year), period_filter(field_name, year, year)) for year in range(decade, decade + 10)
    ]


def fetch_word_cell(
    client: DownloadClient,
    lemma: str,
    periods: Sequence[tuple[str, str]],
    *,
    sample: int,
    seed: int,
    fetched: date,
    limit: int | None = None,
) -> CellFetch:
    """Download a word's works over the periods: a seeded sample of each, or its whole set.

    ``sample`` is the works asked for per period, capped by ``limit`` in a trial and by OpenAlex's
    largest sample. A period whose total is no larger is downloaded whole, by cursor.
    """
    works: dict[str, dict[str, Any]] = {}
    found = []
    for label, base in periods:
        filters = f"{base},abstract.search:{lemma}"
        total = client.count(filters)
        asked = min(sample, limit if limit is not None else sample, MAX_SAMPLE)
        whole_set = total <= asked
        received = 0
        for work in _period_works(client, filters, total, asked, seed, whole_set=whole_set):
            works.setdefault(str(work["id"]), work)
            received += 1
        found.append(PeriodFetch(label, total, asked, received, whole_set))
    return CellFetch(
        works=[work_record(work) for work in works.values()],
        metadata=[
            {name: work.get(name) for name in METADATA_FIELDS} | {"fetched": fetched.isoformat()}
            for work in works.values()
        ],
        periods=found,
    )


def _period_works(
    client: DownloadClient, filters: str, total: int, asked: int, seed: int, *, whole_set: bool
) -> Iterator[dict[str, Any]]:
    if total == 0:
        return
    if whole_set:
        cursor: str | None = "*"
        while cursor:
            works, cursor = client.cursor_page(filters, cursor, select=DOWNLOAD_SELECT)
            if not works:
                return
            yield from works
        return
    for page in range(1, -(-asked // PAGE_SIZE) + 1):
        yield from client.sample_page(filters, asked, seed, page, select=DOWNLOAD_SELECT)
