"""The comparisons (decision agenda 4.7; docs/preprocessing_phase.md, step 8).

A comparison is a target word, a field and two decades, with its purpose: a documented change, a
stable check, an exploratory comparison, or a held-out change or stable word. The development
comparisons are in ``curated/comparisons.tsv``; the held-out ones are in
``curated/held_out_comparisons.tsv``, tracked by DVC like the held-out words. A comparison's id is
``<name>-<field>-<early decade>``, the name being the target's reported name, so no id names a
held-out word.
"""

from __future__ import annotations

import csv
import itertools
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from interpretant.catalog.config import CatalogConfig
from interpretant.catalog.words import Word

Purpose = Literal[
    "documented_change", "stable_check", "exploratory", "held_out_change", "held_out_stable"
]
HELD_OUT_PURPOSES: tuple[Purpose, ...] = ("held_out_change", "held_out_stable")
COLUMNS = ["comparison", "target", "field", "early", "late", "purpose", "evidence"]


class Comparison(BaseModel):
    """One comparison: its id, target lemma, field, two decades, purpose and evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    comparison: str
    target: str
    field: str
    early: int
    late: int
    purpose: Purpose
    evidence: str

    @property
    def is_held_out(self) -> bool:
        """Whether the comparison is one of the held-out set's."""
        return self.purpose in HELD_OUT_PURPOSES

    @property
    def decades(self) -> tuple[int, int]:
        """The early decade and the late one."""
        return self.early, self.late


def build_comparison_id(name: str, field: str, early: int) -> str:
    """A comparison's id from its target's reported name, its field and its early decade."""
    return f"{name}-{field}-{early}"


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
            a number).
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

    Every id is unique and built from the target's reported name, field and early decade; every
    target is a word of the table, held out exactly when the purpose is a held-out one; the field
    and both decades are the corpus's, and the early decade comes before the late one.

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
        if name != build_comparison_id(word.reported_name, comparison.field, comparison.early):
            raise ValueError(f"{name}: the id is not <name>-<field>-<early decade>")
        if comparison.field not in fields:
            raise ValueError(f"{name}: {comparison.field!r} is not a field of the corpus")
        if not set(comparison.decades) <= set(decades):
            raise ValueError(f"{name}: a decade is not one of the corpus's")
        if comparison.early >= comparison.late:
            raise ValueError(f"{name}: the early decade does not come before the late one")


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        lines = itertools.dropwhile(lambda line: line.startswith("#"), handle)
        rows = csv.reader(lines, delimiter="\t")
        header = next(rows, None)
        if header != COLUMNS:
            raise ValueError(f"{path.name}: expected the columns {COLUMNS}, got {header}")
        return [dict(zip(COLUMNS, row, strict=True)) for row in rows]
