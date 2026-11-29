"""The comparisons (decision agenda 4.7; docs/preprocessing_phase.md, step 8).

A comparison is a target word, a field, two periods and n, the usages it draws per period, with its
purpose: a documented change, a stable check, an exploratory comparison, or a held-out change or
stable word. A period is one decade or a run of decades, and the field is a field's code or
``all``, the whole corpus: a development comparison takes two decades of one field, a held-out one
all the decades before a date against the decades from it on, over all fields.

The development comparisons are in ``curated/comparisons.tsv``; the held-out ones are in
``curated/held_out_comparisons.tsv``, tracked by DVC like the held-out words. A comparison's id is
``<name>-<field>-<last decade of its early period>``, the name being the target's reported name, so
no id names a held-out word.
"""

from __future__ import annotations

import csv
import itertools
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from interpretant.catalog.config import CatalogConfig
from interpretant.catalog.parts import ALL_FIELDS
from interpretant.catalog.words import Word

Purpose = Literal[
    "documented_change", "stable_check", "exploratory", "held_out_change", "held_out_stable"
]
HELD_OUT_PURPOSES: tuple[Purpose, ...] = ("held_out_change", "held_out_stable")
COLUMNS = ["comparison", "target", "field", "early", "late", "n", "purpose", "evidence"]
_YEARS_PER_DECADE = 10


class Period(BaseModel):
    """A comparison's period: its first and last decade, the same decade when it is one."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    first: int
    last: int

    @property
    def decades(self) -> tuple[int, ...]:
        """Its decades, in order."""
        return tuple(range(self.first, self.last + _YEARS_PER_DECADE, _YEARS_PER_DECADE))

    def __str__(self) -> str:
        """Its form in the table: ``2010``, or ``1950-1970``."""
        return str(self.first) if self.first == self.last else f"{self.first}-{self.last}"


def _read_period(value: object) -> object:
    """A period's fields from a decade (``2010``) or a first and last decade (``1950-1970``)."""
    if isinstance(value, int):
        return {"first": value, "last": value}
    if isinstance(value, str):
        first, _, last = value.partition("-")
        return {"first": first, "last": last or first}
    return value


_PeriodColumn = Annotated[Period, BeforeValidator(_read_period)]


class Comparison(BaseModel):
    """One comparison: its id, target lemma, field, two periods, n, purpose and evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    comparison: str
    target: str
    field: str
    early: _PeriodColumn
    late: _PeriodColumn
    n: int = Field(gt=0)
    purpose: Purpose
    evidence: str

    @property
    def is_held_out(self) -> bool:
        """Whether the comparison is one of the held-out set's."""
        return self.purpose in HELD_OUT_PURPOSES

    @property
    def periods(self) -> tuple[tuple[str, Period], tuple[str, Period]]:
        """Its two periods with their names, ``early`` then ``late``."""
        return ("early", self.early), ("late", self.late)

    def cells(self, period: Period, fields: Sequence[str]) -> list[tuple[str, int]]:
        """The (field, decade) cells of one of its periods; ``fields`` are the corpus's.

        The cells a download covers: a comparison over all fields has one per field and decade.
        """
        own = list(fields) if self.field == ALL_FIELDS else [self.field]
        return [(field, decade) for field in own for decade in period.decades]

    def pool_cells(self, period: Period) -> list[tuple[str, int]]:
        """The usage pools' (field, decade) rows that one of its periods adds up.

        Its own field in each decade: over all fields, the rows that count each work once.
        """
        return [(self.field, decade) for decade in period.decades]


def build_comparison_id(name: str, field: str, early_last: int) -> str:
    """An id from its target's reported name, its field and its early period's last decade."""
    return f"{name}-{field}-{early_last}"


def load_comparisons(
    catalog: CatalogConfig,
    words: Sequence[Word],
    *,
    fields: Collection[str],
    decades: Collection[int],
) -> list[Comparison]:
    """Read the development comparisons, then the held-out ones, and check them all.

    ``words`` is the word table (``load_words``); ``fields`` and ``decades`` are the corpus's.

    Raises:
        FileNotFoundError: if either file is missing; the held-out file comes from DVC.
        ValueError: if a file's header isn't its columns, or a comparison breaks a rule
            (``check_comparisons``).
        pydantic.ValidationError: if a row is malformed (an unknown purpose, a decade that is not
            a number, an n under 1).
    """
    held_out_path = catalog.held_out_comparisons.path
    if not held_out_path.exists():
        raise FileNotFoundError(f"{held_out_path} is missing: it is tracked by DVC (dvc pull)")
    comparisons = [
        Comparison.model_validate(row)
        for path in (catalog.comparisons.path, held_out_path)
        for row in _read_rows(path)
    ]
    check_comparisons(comparisons, words, fields=fields, decades=decades)
    return comparisons


def check_comparisons(
    comparisons: Sequence[Comparison],
    words: Sequence[Word],
    *,
    fields: Collection[str],
    decades: Collection[int],
) -> None:
    """Refuse comparisons that break a rule of the table.

    Every id is unique and built from the target's reported name, the field and the early period's
    last decade; every target is a word of the table, held out exactly when the purpose is a
    held-out one; the field is the corpus's or ``all``; each period's decades are the corpus's, and
    the early period ends before the late one starts.

    Raises:
        ValueError: naming the first comparison that breaks a rule, by its id.
    """
    by_lemma = {word.lemma: word for word in words}
    seen: set[str] = set()
    for comparison in comparisons:
        name = comparison.comparison
        if name in seen:
            raise ValueError(f"the comparison {name!r} appears twice")
        seen.add(name)
        word = by_lemma.get(comparison.target)
        if word is None:
            raise ValueError(f"{name}: its target is not a word of the table")
        if word.held_out != comparison.is_held_out:
            kind = "a held-out" if word.held_out else "a development"
            raise ValueError(f"{name}: {kind} word with the purpose {comparison.purpose}")
        if name != build_comparison_id(word.reported_name, comparison.field, comparison.early.last):
            raise ValueError(
                f"{name}: the id is not <name>-<field>-<last decade of the early period>"
            )
        if comparison.field != ALL_FIELDS and comparison.field not in fields:
            raise ValueError(f"{name}: {comparison.field!r} is not a field of the corpus")
        for _, period in comparison.periods:
            if period.first > period.last:
                raise ValueError(f"{name}: a period ends before it starts")
            if not set(period.decades) <= set(decades):
                raise ValueError(f"{name}: a decade is not one of the corpus's")
        if comparison.early.last >= comparison.late.first:
            raise ValueError(f"{name}: the early period does not end before the late one starts")


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        lines = itertools.dropwhile(lambda line: line.startswith("#"), handle)
        rows = csv.reader(lines, delimiter="\t")
        header = next(rows, None)
        if header != COLUMNS:
            raise ValueError(f"{path.name}: expected the columns {COLUMNS}, got {header}")
        return [dict(zip(COLUMNS, row, strict=True)) for row in rows]
