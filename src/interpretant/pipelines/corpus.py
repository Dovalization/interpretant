"""What the corpus stages share: the selected cells, their works and parts, and the counts.

The regular samples' cells and the word downloads' cells are listed apart (``corpus_cells``,
``download_cells``), so a stage reads the downloads only where it asks for them: the corpus-level
decisions are made on the regular samples and applied to the downloads (decision agenda 4.8;
docs/preprocessing_phase.md, step 8).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import polars as pl

from interpretant.catalog.config import CatalogConfig
from interpretant.catalog.metadata import metadata_work_ids
from interpretant.catalog.parts import REGULAR_SOURCE, Part, read_source_token
from interpretant.catalog.raw import RawCell, list_raw_cells, load_raw_cell
from interpretant.corpus.works import RawAbstract, merge_cells, part_of
from interpretant.pipelines.params import CorpusSelection
from interpretant.pipelines.progress import Progress


@dataclass(frozen=True)
class CorpusResult:
    """What a corpus stage wrote, and how many abstracts each rule dropped, removed or flagged."""

    abstract_count: int
    parts: list[str]
    dropped_counts: dict[str, int]
    removal_counts: dict[str, int]
    flag_counts: dict[str, int]


def corpus_cells(catalog: CatalogConfig, selection: CorpusSelection) -> list[RawCell]:
    """The selected fields' and decades' regular raw cells, sorted by field and decade.

    Raises:
        ValueError: if no raw cell matches the selection.
    """
    cells = [
        cell
        for cell in list_raw_cells(catalog)
        if cell.field in selection.fields and cell.decade in selection.decades
    ]
    if not cells:
        raise ValueError(
            f"no raw cell for fields {selection.fields} in decades {selection.decades}"
        )
    return cells


def download_cells(catalog: CatalogConfig, selection: CorpusSelection) -> list[RawCell]:
    """The word downloads' raw cells in the selected fields and decades, sorted; none before any."""
    return [
        cell
        for cell in list_raw_cells(catalog, downloads=True)
        if cell.token and cell.field in selection.fields and cell.decade in selection.decades
    ]


def all_cells(catalog: CatalogConfig, selection: CorpusSelection) -> list[RawCell]:
    """The selected regular cells, then the word downloads' cells: what a per-part stage reads.

    Raises:
        ValueError: if no regular raw cell matches the selection.
    """
    return [*corpus_cells(catalog, selection), *download_cells(catalog, selection)]


def corpus_parts(cells: Sequence[RawCell]) -> list[str]:
    """The parts the cells make, one per cell, in order: a download's part carries its token."""
    return [cell.part.name for cell in cells]


def load_corpus_works(
    catalog: CatalogConfig, cells: Sequence[RawCell], progress: Progress
) -> list[RawAbstract]:
    """The cells' works merged, one record per work, once every work's metadata is checked.

    Raises:
        ValueError: if a cell's metadata has not been fetched or lacks a work.
    """
    progress.stage("merging the raw cells")
    abstracts = merge_cells(
        ((cell.field, load_raw_cell(catalog, cell)) for cell in cells), source=REGULAR_SOURCE
    )
    progress.stage("checking the work metadata")
    _check_metadata(catalog, cells, abstracts)
    return abstracts


def load_download_works(
    catalog: CatalogConfig, cells: Sequence[RawCell], progress: Progress
) -> list[RawAbstract]:
    """The download cells' works, one record per work of each word's download, metadata checked.

    A word's cells are merged like the regular ones: a work downloaded for several fields is one
    record listing them, with the source ``download:<token>``. The same work in two words'
    downloads, or in a regular cell too, is a record under each source.

    Raises:
        ValueError: if a cell's metadata is missing or lacks a work.
    """
    progress.stage("merging the download cells")
    abstracts: list[RawAbstract] = []
    for token in sorted({cell.token for cell in cells}):
        token_cells = [cell for cell in cells if cell.token == token]
        abstracts += merge_cells(
            ((cell.field, load_raw_cell(catalog, cell)) for cell in token_cells),
            source=token_cells[0].part.source,
        )
    progress.stage("checking the downloads' work metadata")
    _check_metadata(catalog, cells, abstracts)
    return abstracts


def works_by_part(abstracts: Iterable[RawAbstract]) -> dict[str, list[RawAbstract]]:
    """The abstracts grouped by part, in their order within each part."""
    groups: dict[str, list[RawAbstract]] = {}
    for abstract in abstracts:
        groups.setdefault(abstract_part(abstract), []).append(abstract)
    return groups


def abstract_part(abstract: RawAbstract) -> str:
    """The part an abstract belongs to: its first field, its decade and its source's token."""
    field, decade = part_of(abstract)
    return Part(field, decade, read_source_token(abstract.source)).name


def part_name(field: str, decade: int) -> str:
    """A part of the corpus tables: the abstracts whose first field is ``field``, in a decade."""
    return f"{field}_{decade}"


def _check_metadata(
    catalog: CatalogConfig, cells: Sequence[RawCell], abstracts: Sequence[RawAbstract]
) -> None:
    """Refuse cells whose metadata has not been fetched or lacks one of the works."""
    try:
        fetched = metadata_work_ids(catalog, cells)
    except FileNotFoundError as exc:
        raise ValueError(f"{exc}: run `interpretant fetch-metadata`") from exc
    unfetched = {abstract.work_id for abstract in abstracts} - fetched
    if unfetched:
        raise ValueError(
            f"{len(unfetched)} works have no metadata record: run `interpretant fetch-metadata`"
        )


def summarise(tables: Mapping[str, pl.DataFrame]) -> CorpusResult:
    """The counts of a stage's parts: rows, and each drop, removal and flag reason."""
    table = pl.concat(tables.values())
    return CorpusResult(
        abstract_count=table.height,
        parts=list(tables),
        dropped_counts=_counts(table["dropped_reason"].drop_nulls()),
        removal_counts=_counts(table["removals"].explode().drop_nulls().struct.field("reason")),
        flag_counts=_counts(table["flags"].explode().drop_nulls()),
    )


def combine_results(results: Iterable[CorpusResult]) -> CorpusResult:
    """One result for several parts' results: rows and every reason's count added up."""
    results = list(results)
    return CorpusResult(
        abstract_count=sum(result.abstract_count for result in results),
        parts=[part for result in results for part in result.parts],
        dropped_counts=_added(result.dropped_counts for result in results),
        removal_counts=_added(result.removal_counts for result in results),
        flag_counts=_added(result.flag_counts for result in results),
    )


def _added(counts: Iterable[Mapping[str, int]]) -> dict[str, int]:
    total: Counter[str] = Counter()
    for count in counts:
        total.update(count)
    return dict(total.most_common())


def _counts(reasons: pl.Series) -> dict[str, int]:
    return {str(reason): count for reason, count in Counter(reasons.to_list()).most_common()}
