"""The held-out comparisons' draft (`scripts/review/draft_held_out_comparisons.py`): the rule."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from interpretant.catalog.words import Word

REPOSITORY = Path(__file__).resolve().parents[1]
FIELDS = ["ai", "cogpsych", "neuroscience"]
DECADES = [1980, 1990, 2000, 2010]
SHIFTED = "held-out:aaaaaaaaaaaa"
STEADY = "held-out:bbbbbbbbbbbb"
WORDS = [
    Word(lemma="attention", pos=("NOUN",), match="lemma", held_out=False),
    Word(lemma="shifted", pos=("NOUN",), match="lemma", held_out=True, sealed_name=SHIFTED),
    Word(lemma="steady", pos=("NOUN",), match="lemma", held_out=True, sealed_name=STEADY),
]


def load_script() -> ModuleType:
    """The drafting script as a module."""
    path = REPOSITORY / "scripts" / "review" / "draft_held_out_comparisons.py"
    spec = importlib.util.spec_from_file_location("draft_held_out_comparisons_script", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["draft_held_out_comparisons_script"] = module
    spec.loader.exec_module(module)
    return module


script = load_script()


def change(
    arrival: int | None = 2000,
    fields: tuple[str, ...] = ("artificial intelligence", "neuroscience"),
) -> dict[str, Any]:
    return {"lemma": "shifted", "kind": "change", "arrival_decade": arrival, "field": list(fields)}


def stable(fields: tuple[str, ...] = ("cognitive psychology", "neuroscience")) -> dict[str, Any]:
    return {"lemma": "steady", "kind": "stable", "arrival_decade": None, "field": list(fields)}


COUNTS = {
    # The change: neuroscience has more in its smaller period (1990s) than AI
    ("shifted", "ai", 1990): 60,
    ("shifted", "ai", 2000): 900,
    ("shifted", "neuroscience", 1990): 120,
    ("shifted", "neuroscience", 2000): 300,
    # The stable word: cogpsych 2000s-2010s holds the most in its smaller period
    ("steady", "cogpsych", 1980): 40,
    ("steady", "cogpsych", 1990): 200,
    ("steady", "cogpsych", 2000): 450,
    ("steady", "cogpsych", 2010): 500,
    ("steady", "neuroscience", 2000): 430,
    ("steady", "neuroscience", 2010): 900,
    # A development word is never drafted
    ("attention", "ai", 2010): 999,
}


def draft(
    *records: dict[str, Any], counts: dict[tuple[str, str, int], int] | None = None
) -> list[Any]:
    drafts: list[Any] = script.draft_comparisons(
        list(records), WORDS, COUNTS if counts is None else counts, fields=FIELDS, decades=DECADES
    )
    return drafts


def test_a_change_compares_the_decade_before_its_arrival_with_the_arrival_decade() -> None:
    [shifted, steady] = draft(change(), stable())

    assert shifted.comparison.decades == (1990, 2000)
    assert shifted.comparison.field == "neuroscience"
    assert shifted.comparison.comparison == f"{SHIFTED}-neuroscience-1990"
    assert shifted.comparison.purpose == "held_out_change"
    assert shifted.comparison.evidence == "arrival 2000"
    assert shifted.usages == (120, 300)
    assert shifted.flags == ()
    assert steady.comparison.comparison == f"{STEADY}-cogpsych-2000"
    assert steady.comparison.purpose == "held_out_stable"
    assert steady.usages == (450, 500)


def test_a_tie_goes_to_more_usages_then_the_later_pair_then_the_first_field() -> None:
    counts = {
        ("shifted", "ai", 1990): 100,
        ("shifted", "ai", 2000): 100,
        ("shifted", "neuroscience", 1990): 100,
        ("shifted", "neuroscience", 2000): 400,
        ("steady", "cogpsych", 1980): 300,
        ("steady", "cogpsych", 1990): 300,
        ("steady", "cogpsych", 2000): 300,
        ("steady", "cogpsych", 2010): 300,
        ("steady", "neuroscience", 2000): 300,
        ("steady", "neuroscience", 2010): 300,
    }

    [shifted, steady] = draft(change(), stable(), counts=counts)

    assert shifted.comparison.field == "neuroscience"
    # Every pair ties on both counts: the later pair (2000s-2010s), then cogpsych first
    assert (steady.comparison.field, steady.comparison.decades) == ("cogpsych", (2000, 2010))


def test_a_thin_period_and_a_missing_decade_before_are_flagged() -> None:
    [thin] = draft(change(fields=("artificial intelligence",)), stable())[:1]
    [early, _] = draft(change(arrival=1980), stable())

    assert thin.flags == ()
    assert draft(change(fields=("artificial intelligence",)), stable(), counts={})[0].flags == (
        "under 50 usable usages in a period",
    )
    assert early.comparison.decades == (1970, 1980)
    assert "no decade before the arrival" in early.flags


def test_the_evidence_must_name_the_held_out_words_once() -> None:
    with pytest.raises(ValueError, match="do not name the same words"):
        draft(change())
    with pytest.raises(ValueError, match="do not name the same words"):
        draft(change(), stable(), stable())


def test_a_field_outside_the_corpus_or_a_change_without_arrival_is_refused() -> None:
    with pytest.raises(ValueError, match="fields not in the corpus"):
        draft(change(fields=("sociology",)), stable())
    with pytest.raises(ValueError, match="no arrival decade"):
        draft(change(arrival=None), stable())


def test_the_table_holds_lemmas_but_the_description_only_sealed_names() -> None:
    drafts = draft(change(), stable())

    table = script.render_table(drafts)
    description = script.describe(drafts, WORDS)

    assert table.startswith("# The held-out comparisons")
    assert "\tshifted\tneuroscience\t1990\t2000\theld_out_change\tarrival 2000\n" in table
    assert "shifted" not in description and "steady" not in description
    assert SHIFTED in description and STEADY in description
    assert description.endswith("2 comparisons drafted, 0 flagged")
