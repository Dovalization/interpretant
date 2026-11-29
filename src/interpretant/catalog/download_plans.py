"""The download plans (decision agenda 4.8; docs/preprocessing_phase.md, step 8).

A plan is a curated decision, approved by the author before anything is fetched: one row per cell
a word is downloaded in, with how it is sampled. Development words' plans are committed under
``curated/download_plans/``; held-out words' plans are under ``curated/held_out_download_plans/``,
tracked by DVC, one file per plan date. A downloaded word is downloaded in every cell of its
comparisons' periods: one source per word.
"""

from __future__ import annotations

import csv
import itertools
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from interpretant.catalog.comparisons import Comparison
from interpretant.catalog.config import CatalogConfig
from interpretant.catalog.words import Word

COLUMNS = ["word", "field", "decade", "by", "target_pool", "sample", "reason"]
_SUFFIX = ".tsv"


class DownloadRow(BaseModel):
    """One planned cell: a word in a field and decade, sampled per decade or per year.

    ``sample`` is the number of works asked for in the decade, or in each of its years when ``by``
    is ``year``; ``target_pool`` the usage pool the sample aims at, per decade or per year.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    word: str
    field: str
    decade: int
    by: Literal["decade", "year"]
    target_pool: int = Field(gt=0)
    sample: int = Field(gt=0)
    reason: str


def load_download_plans(
    catalog: CatalogConfig,
    words: Sequence[Word],
    *,
    fields: Collection[str],
    decades: Collection[int],
) -> list[DownloadRow]:
    """Every plan's rows, development plans first, each folder's files in date order.

    The held-out plans' folder may be missing (no held-out word downloaded, or DVC not pulled).

    Raises:
        ValueError: if a file's header isn't its columns, or a row breaks a rule
            (``check_download_plans``).
        pydantic.ValidationError: if a row is malformed.
    """
    development = _read_folder(catalog.download_plans.path)
    held_out = _read_folder(catalog.held_out_download_plans.path)
    check_download_plans(development, words, fields=fields, decades=decades, held_out=False)
    check_download_plans(held_out, words, fields=fields, decades=decades, held_out=True)
    rows = development + held_out
    _refuse_repeated_cells(rows)
    return rows


def check_download_plans(
    rows: Sequence[DownloadRow],
    words: Sequence[Word],
    *,
    fields: Collection[str],
    decades: Collection[int],
    held_out: bool,
) -> None:
    """Refuse rows of the wrong kind of word, or whose field or decade is not the corpus's.

    Raises:
        ValueError: naming the first row that breaks a rule, by its cell.
    """
    by_lemma = {word.lemma: word for word in words}
    for row in rows:
        word = by_lemma.get(row.word)
        # A held-out word appears only by its token, even in an error
        cell = f"{word.download_token if word else '?'} {row.field} {row.decade}"
        if word is None:
            raise ValueError(f"{cell}: the word is not in the word table")
        if word.held_out != held_out:
            kind = (
                "a held-out word in a development plan"
                if word.held_out
                else ("a development word in a held-out plan")
            )
            raise ValueError(f"{cell}: {kind}")
        if row.field not in fields:
            raise ValueError(f"{cell}: {row.field!r} is not a field of the corpus")
        if row.decade not in decades:
            raise ValueError(f"{cell}: {row.decade} is not a decade of the corpus")


def find_missing_cells(
    rows: Sequence[DownloadRow], comparisons: Sequence[Comparison], *, fields: Sequence[str]
) -> list[tuple[str, str, int]]:
    """The comparison cells of downloaded words that no plan covers: (comparison id, field, decade).

    One source per word: once a word is downloaded, every cell of its comparisons' periods must
    be. ``fields`` are the corpus's, for the comparisons over all of them.
    """
    downloaded = {row.word for row in rows}
    planned = {(row.word, row.field, row.decade) for row in rows}
    return [
        (comparison.comparison, field, decade)
        for comparison in comparisons
        if comparison.target in downloaded
        for _, period in comparison.periods
        for field, decade in comparison.cells(period, fields)
        if (comparison.target, field, decade) not in planned
    ]


def _refuse_repeated_cells(rows: Sequence[DownloadRow]) -> None:
    seen: set[tuple[str, str, int]] = set()
    for row in rows:
        key = (row.word, row.field, row.decade)
        if key in seen:
            raise ValueError(f"a cell is planned twice ({row.field} {row.decade})")
        seen.add(key)


def read_download_plan(path: Path) -> list[DownloadRow]:
    """One plan file's rows, unchecked against the word table.

    Raises:
        ValueError: if the file's header isn't its columns.
        pydantic.ValidationError: if a row is malformed.
    """
    return [DownloadRow.model_validate(row) for row in _read_rows(path)]


def _read_folder(folder: Path) -> list[DownloadRow]:
    files = sorted(folder.glob(f"*{_SUFFIX}")) if folder.exists() else []
    return [row for path in files for row in read_download_plan(path)]


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        lines = itertools.dropwhile(lambda line: line.startswith("#"), handle)
        rows = csv.reader(lines, delimiter="\t")
        header = next(rows, None)
        if header != COLUMNS:
            raise ValueError(f"{path.name}: expected the columns {COLUMNS}, got {header}")
        return [dict(zip(COLUMNS, row, strict=True)) for row in rows]
