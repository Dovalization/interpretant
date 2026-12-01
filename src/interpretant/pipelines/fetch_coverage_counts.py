"""OpenAlex's coverage counts per field and decade (inference step I1; docs/corpus_audit.md, 3).

For each field and decade of the corpus, under the corpus's own filters: OpenAlex's count of works
with or without an abstract (``corpus.openalex.works_filter``, the cell's filter less
``has_abstract``) and of works with one (``cell_filter``), and for both the counts by publisher
(the ten largest) and by open access. Run by hand, not as a stage: a few hundred counting requests,
its file registered with ``dvc add``. The counts are today's, not those of the day the corpus was
sampled.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from interpretant.corpus.openalex import cell_filter, works_filter

# OpenAlex's group_by fields: the primary source's host organisation, and open access
PUBLISHER_GROUP = "primary_location.source.host_organization"
OPEN_ACCESS_GROUP = "open_access.is_oa"
TOP_PUBLISHERS = 10
# Per measure (works, with an abstract): a count, the publishers and open access
REQUESTS_PER_CELL = 6
# Sends one filter; returns OpenAlex's count of matching works
Count = Callable[[str], int]
# Sends one filter and a group_by field; returns each group's name and count
CountGroups = Callable[[str, str], Sequence[tuple[str, int]]]


class RequestBudgetError(RuntimeError):
    """The fetch needs more requests than the run may send."""


def count_coverage_requests(fields: Sequence[str], decades: Sequence[int]) -> int:
    """The requests a fetch of these fields and decades sends."""
    return len(fields) * len(decades) * REQUESTS_PER_CELL


def fetch_coverage_counts(
    fields: Sequence[str],
    decades: Sequence[int],
    count: Count,
    count_groups: CountGroups,
    *,
    fetched: str,
    max_requests: int,
) -> list[dict[str, Any]]:
    """Every cell's coverage counts, as rows of the coverage counts table (``catalog``).

    Raises:
        RequestBudgetError: if the fetch needs more than ``max_requests`` requests; nothing is
            asked.
    """
    needed = count_coverage_requests(fields, decades)
    if needed > max_requests:
        raise RequestBudgetError(
            f"the fetch needs {needed} requests, more than the {max_requests} allowed"
        )
    return [
        row
        for field in fields
        for decade in decades
        for row in fetch_cell_counts(field, decade, count, count_groups, fetched=fetched)
    ]


def fetch_cell_counts(
    field: str, decade: int, count: Count, count_groups: CountGroups, *, fetched: str
) -> list[dict[str, Any]]:
    """One cell's counts in all, by publisher (the ten largest) and by open access, two ways.

    Each for every work and for the works with an abstract.
    """
    rows = []
    measures = (
        ("works", works_filter(field, decade)),
        ("with_abstract", cell_filter(field, decade)),
    )
    for measure, filters in measures:
        publishers = sorted(
            count_groups(filters, PUBLISHER_GROUP), key=lambda group: group[1], reverse=True
        )
        groups = [
            ("all", "", count(filters)),
            *[("publisher", name, total) for name, total in publishers[:TOP_PUBLISHERS]],
            *[
                ("open_access", name, total)
                for name, total in count_groups(filters, OPEN_ACCESS_GROUP)
            ],
        ]
        rows += [
            {
                "field": field,
                "decade": decade,
                "measure": measure,
                "group": group,
                "key": key,
                "count": total,
                "fetched": fetched,
            }
            for group, key, total in groups
        ]
    return rows
