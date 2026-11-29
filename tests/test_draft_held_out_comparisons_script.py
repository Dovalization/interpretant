"""The held-out comparisons' draft (`scripts/review/draft_held_out_comparisons.py`): the rule."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from interpretant.catalog.comparisons import Period
from interpretant.catalog.words import Word

REPOSITORY = Path(__file__).resolve().parents[1]
FIELDS = ["ai", "cogpsych", "neuroscience"]
DECADES = [1980, 1990, 2000, 2010]
SEALED = {
    "shifted": "held-out:aaaaaaaaaaaa",
    "steady": "held-out:bbbbbbbbbbbb",
    "moved": "held-out:cccccccccccc",
    "calm": "held-out:dddddddddddd",
    "quiet": "held-out:eeeeeeeeeeee",
}
SHIFTED, STEADY = SEALED["shifted"], SEALED["steady"]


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


def words(*lemmas: str) -> list[Word]:
    development = Word(lemma="attention", pos=("NOUN",), match="lemma", held_out=False)
    return [development] + [
        Word(lemma=lemma, pos=("NOUN",), match="lemma", held_out=True, sealed_name=SEALED[lemma])
        for lemma in lemmas
    ]


def change(lemma: str = "shifted", arrival: int | None = 2000) -> dict[str, Any]:
    return {"lemma": lemma, "kind": "change", "arrival_decade": arrival}


def stable(lemma: str = "steady") -> dict[str, Any]:
    return {"lemma": lemma, "kind": "stable", "arrival_decade": None}


COUNTS = {
    # The change: 90 usages before the 2000s over two fields, 800 from then on
    ("shifted", "ai", 1980): 10,
    ("shifted", "ai", 1990): 60,
    ("shifted", "neuroscience", 1990): 20,
    ("shifted", "ai", 2000): 300,
    ("shifted", "neuroscience", 2010): 500,
    # The stable word: 240 before the 2000s, 1,380 from then on
    ("steady", "cogpsych", 1980): 40,
    ("steady", "cogpsych", 1990): 200,
    ("steady", "cogpsych", 2000): 450,
    ("steady", "cogpsych", 2010): 500,
    ("steady", "neuroscience", 2000): 430,
    # A development word is never drafted
    ("attention", "ai", 2010): 999,
}


def draft(
    *records: dict[str, Any], counts: dict[tuple[str, str, int], int] | None = None
) -> list[Any]:
    drafts: list[Any] = script.draft_comparisons(
        list(records),
        words(*(record["lemma"] for record in records)),
        COUNTS if counts is None else counts,
        decades=DECADES,
        sizes=script.Sizes(floor=50, cap=500, fields=FIELDS),
    )
    return drafts


def test_a_change_splits_all_decades_and_fields_at_its_arrival() -> None:
    [shifted, _] = draft(change(), stable())

    assert shifted.comparison.early == Period(first=1980, last=1990)
    assert shifted.comparison.late == Period(first=2000, last=2010)
    assert shifted.comparison.field == "all"
    assert shifted.comparison.comparison == f"{SHIFTED}-all-1990"
    assert shifted.comparison.purpose == "held_out_change"
    assert shifted.comparison.evidence == "arrival 2000"
    assert shifted.pools == (90, 800)
    assert shifted.comparison.n == 90
    assert shifted.flags == ()


def test_a_stable_word_takes_a_changes_periods_and_n() -> None:
    [shifted, steady] = draft(change(), stable())

    assert steady.comparison.comparison == f"{STEADY}-all-1990"
    assert (steady.comparison.early, steady.comparison.late) == (
        shifted.comparison.early,
        shifted.comparison.late,
    )
    assert steady.comparison.purpose == "held_out_stable"
    assert steady.comparison.evidence == f"stable; periods and n of {SHIFTED}-all-1990"
    assert steady.pools == (240, 1380)
    assert steady.comparison.n == 90


def test_n_is_the_smaller_pool_between_the_floor_and_the_cap() -> None:
    large = {
        ("shifted", "ai", 1990): 700,
        ("shifted", "ai", 2000): 900,
        ("steady", "ai", 1990): 300,
        ("steady", "ai", 2010): 800,
    }

    [shifted, steady] = draft(change(), stable(), counts=large)

    assert shifted.comparison.n == 500
    # The stable word's own smaller pool is under the change's n
    assert steady.comparison.n == 300


def test_a_change_with_a_pool_under_the_floor_is_flagged_and_not_mirrored() -> None:
    counts = COUNTS | {("moved", "ai", 1980): 20, ("moved", "ai", 2000): 400}

    [moved, shifted, steady] = draft(
        change("moved", arrival=1990), change(), stable(), counts=counts
    )

    assert moved.pools == (20, 400)
    assert moved.flags == ("a period's pool is under 50: not measurable",)
    assert moved.comparison.n == 50
    assert steady.comparison.evidence == f"stable; periods and n of {shifted.comparison.comparison}"


def test_the_stable_words_take_the_measurable_changes_in_a_seeded_order() -> None:
    counts = {
        (lemma, "ai", decade): 100
        for lemma in ("shifted", "moved", "steady", "calm", "quiet")
        for decade in DECADES
    }
    records = [
        change(),
        change("moved", arrival=1990),
        stable(),
        stable("calm"),
        stable("quiet"),
    ]

    drafts = {item.comparison.target: item.comparison for item in draft(*records, counts=counts)}

    # The changes by arrival decade; the stable words by the seeded hash of their sealed names
    changes = [drafts["moved"], drafts["shifted"]]
    order = sorted(
        ("steady", "calm", "quiet"),
        key=lambda lemma: hashlib.sha256(f"20261413:{SEALED[lemma]}".encode()).hexdigest(),
    )
    for position, lemma in enumerate(order):
        mirrored = changes[position % 2]
        assert (drafts[lemma].early, drafts[lemma].late) == (mirrored.early, mirrored.late)
        assert drafts[lemma].evidence == f"stable; periods and n of {mirrored.comparison}"


def test_the_evidence_must_name_the_held_out_words_once() -> None:
    sizes = script.Sizes(floor=50, cap=500, fields=FIELDS)

    with pytest.raises(ValueError, match="do not name the same words"):
        script.draft_comparisons(
            [change()], words("shifted", "steady"), COUNTS, decades=DECADES, sizes=sizes
        )
    with pytest.raises(ValueError, match="do not name the same words"):
        script.draft_comparisons(
            [change(), stable(), stable()],
            words("shifted", "steady"),
            COUNTS,
            decades=DECADES,
            sizes=sizes,
        )


def test_a_change_without_an_arrival_or_a_period_before_it_is_refused() -> None:
    with pytest.raises(ValueError, match="no arrival decade"):
        draft(change(arrival=None), stable())
    with pytest.raises(ValueError, match=f"{SHIFTED}: an arrival in 1980 has no period before"):
        draft(change(arrival=1980), stable())
    with pytest.raises(ValueError, match="an arrival in 2020 has no period before"):
        draft(change(arrival=2020), stable())


def test_stable_words_need_a_measurable_change() -> None:
    with pytest.raises(ValueError, match="no change is measurable"):
        draft(change(), stable(), counts={})


def test_the_table_holds_lemmas_but_the_description_only_sealed_names() -> None:
    drafts = draft(change(), stable())

    table = script.render_table(drafts)
    description = script.describe(drafts, words("shifted", "steady"))

    assert table.startswith("# The held-out comparisons")
    assert (
        f"{SHIFTED}-all-1990\tshifted\tall\t1980-1990\t2000-2010\t90\theld_out_change\t"
        "arrival 2000\n"
    ) in table
    assert "shifted" not in description and "steady" not in description
    assert f"{SHIFTED} held_out_change 1980-1990 | 2000-2010: pools 90 / 800, n 90" in description
    assert STEADY in description
    assert description.endswith("2 comparisons drafted, 0 flagged")
