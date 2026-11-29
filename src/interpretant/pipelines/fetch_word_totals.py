"""OpenAlex's word totals for the comparison cells short of n (decision agenda 4.8).

For each comparison period of one cell (one field, one decade) whose usage pool is under the
comparison's n, OpenAlex's count of works in that field and decade whose abstract holds the
target, with the filters a word download uses (``corpus.openalex.cell_filter`` and
``abstract.search``): how far a download could raise the cell. Run by hand, not as a stage; its
file is registered with ``dvc add``. A held-out word is searched by its lemma and recorded under
its comparison's id, which holds only its sealed name. A period over several cells is not asked
about: the held-out comparisons cover all fields, and their downloads are a later decision
(step 8).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from interpretant.catalog.comparisons import Comparison
from interpretant.corpus.openalex import cell_filter

# The usage pools by (lemma, field, decade)
PoolCounts = Mapping[tuple[str, str, int], int]


@dataclass(frozen=True)
class ShortCell:
    """A comparison cell short of n: its comparison, target, field, decade and pool."""

    comparison: str
    target: str
    field: str
    decade: int
    pool: int


class TooManyRequestsError(RuntimeError):
    """More cells are short of n than the run may ask OpenAlex about."""


def find_short_cells(
    comparisons: Sequence[Comparison], pools: PoolCounts, *, fields: Sequence[str]
) -> list[ShortCell]:
    """Every comparison period of one cell whose pool is under n, in the comparisons' order.

    ``fields`` are the corpus's, for the comparisons over all of them.
    """
    one_cell_periods = [
        (comparison, cells[0])
        for comparison in comparisons
        for _, period in comparison.periods
        if len(cells := comparison.cells(period, fields)) == 1
    ]
    return [
        ShortCell(comparison.comparison, comparison.target, field, decade, pool)
        for comparison, (field, decade) in one_cell_periods
        if (pool := pools.get((comparison.target, field, decade), 0)) < comparison.n
    ]


def build_word_filter(target: str, field: str, decade: int) -> str:
    """The OpenAlex filter of a word download's cell: the cell's filter and the abstract search."""
    return f"{cell_filter(field, decade)},abstract.search:{target}"


def fetch_word_totals(
    cells: Sequence[ShortCell],
    count: Callable[[str], int],
    *,
    fetched: str,
    max_requests: int,
) -> list[dict[str, Any]]:
    """OpenAlex's total for each cell, one request each, recorded under the comparison's id.

    ``count`` sends one filter and returns OpenAlex's count of matching works.

    Raises:
        TooManyRequestsError: if more cells than ``max_requests`` are short of n; nothing is
            asked.
    """
    if len(cells) > max_requests:
        raise TooManyRequestsError(
            f"{len(cells)} cells are short of n, more than the {max_requests} requests allowed"
        )
    return [
        {
            "comparison": cell.comparison,
            "decade": cell.decade,
            "total": count(build_word_filter(cell.target, cell.field, cell.decade)),
            "fetched": fetched,
        }
        for cell in cells
    ]
