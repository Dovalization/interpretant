"""OpenAlex's word totals for the comparison cells under the floor (decision agenda 4.8).

For each comparison cell (a comparison and one of its decades) whose usage pool is under the
floor, OpenAlex's count of works in that field and decade whose abstract holds the target, with
the filters a word download uses (``corpus.openalex.cell_filter`` and ``abstract.search``): how
far a download could raise the cell. Run by hand, not as a stage; its file is registered with
``dvc add``. A held-out word is searched by its lemma and recorded under its comparison's id,
which holds only its sealed name.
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
class CellUnderFloor:
    """A comparison cell under the floor: its comparison, target, field, decade and pool."""

    comparison: str
    target: str
    field: str
    decade: int
    pool: int


class TooManyRequestsError(RuntimeError):
    """More cells are under the floor than the run may ask OpenAlex about."""


def find_cells_under_floor(
    comparisons: Sequence[Comparison], pools: PoolCounts, *, floor: int
) -> list[CellUnderFloor]:
    """Every comparison cell whose pool is under the floor, in the comparisons' order."""
    return [
        CellUnderFloor(comparison.comparison, comparison.target, comparison.field, decade, pool)
        for comparison in comparisons
        for decade in comparison.decades
        if (pool := pools.get((comparison.target, comparison.field, decade), 0)) < floor
    ]


def build_word_filter(target: str, field: str, decade: int) -> str:
    """The OpenAlex filter of a word download's cell: the cell's filter and the abstract search."""
    return f"{cell_filter(field, decade)},abstract.search:{target}"


def fetch_word_totals(
    cells: Sequence[CellUnderFloor],
    count: Callable[[str], int],
    *,
    fetched: str,
    max_requests: int,
) -> list[dict[str, Any]]:
    """OpenAlex's total for each cell, one request each, recorded under the comparison's id.

    ``count`` sends one filter and returns OpenAlex's count of matching works.

    Raises:
        TooManyRequestsError: if more cells than ``max_requests`` are under the floor; nothing is
            asked.
    """
    if len(cells) > max_requests:
        raise TooManyRequestsError(
            f"{len(cells)} cells are under the floor, more than the {max_requests} requests allowed"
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
