"""The author's damage check (`scripts/review/damage_check.py`): its draw and its score."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType

import pytest

from interpretant.catalog.junk_gate import JunkLabel, JunkLabels

REPOSITORY = Path(__file__).resolve().parents[1]
DECADES = range(1950, 2030, 10)


def load_script() -> ModuleType:
    """The check's script as a module."""
    path = REPOSITORY / "scripts" / "review" / "damage_check.py"
    spec = importlib.util.spec_from_file_location("damage_check_script", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["damage_check_script"] = module
    spec.loader.exec_module(module)
    return module


script = load_script()


def build_label(
    number: int,
    decade: int,
    *,
    damaged: bool,
    item_set: str = "labelled",
    verdict: str = "abstract",
    sentence: str = "own",
    work: str | None = None,
) -> JunkLabel:
    return JunkLabel(
        set=item_set,
        stratum=None,
        work_id=work or f"W{number}",
        part="part",
        decade=decade,
        word="word",
        content_key=f"key{number}",
        verdict=verdict,
        kind="none" if verdict == "abstract" else "fragment",
        sentence=sentence,
        damaged="yes" if damaged else "no",
    )


def build_labels(per_group: int = 6) -> JunkLabels:
    """In each decade, ``per_group`` of L's own-prose items marked damaged and as many unmarked."""
    items: dict[str, JunkLabel] = {}
    for decade in DECADES:
        for damaged in (True, False):
            for _ in range(per_group):
                number = len(items)
                items[f"S{number:04d}"] = build_label(number, decade, damaged=damaged)
    return JunkLabels(codebook_sha256="c" * 64, items=items)


def test_the_draw_is_forty_items_five_a_decade_half_marked_damaged() -> None:
    labels = build_labels()

    drawn = script.draw_damage_check(labels, script.SEED)

    assert len(drawn) == 40
    assert Counter(entry["group"] for entry in drawn) == {"damaged": 20, "clean": 20}
    assert Counter(entry["decade"] for entry in drawn) == dict.fromkeys(DECADES, 5)
    damaged_by_decade = Counter(entry["decade"] for entry in drawn if entry["group"] == "damaged")
    assert [damaged_by_decade[decade] for decade in DECADES] == [3, 2, 3, 2, 3, 2, 3, 2]
    assert all(
        (labels.items[entry["id"]].damaged == "yes") == (entry["group"] == "damaged")
        for entry in drawn
    )
    assert drawn == script.draw_damage_check(labels, script.SEED)
    groups = [entry["group"] for entry in drawn]
    assert groups != sorted(groups) and groups != sorted(groups, reverse=True)


def test_the_draw_takes_only_own_prose_items_of_the_labelled_set_one_per_record() -> None:
    labels = build_labels(per_group=3)
    others = {
        "X0001": build_label(9001, 1950, damaged=True, item_set="enrichment"),
        "X0002": build_label(9002, 1950, damaged=True, item_set="confirmation"),
        "X0003": build_label(9003, 1950, damaged=True, verdict="junk", sentence="none"),
        "X0004": build_label(9004, 1950, damaged=True, sentence="other"),
        "X0005": build_label(9005, 1960, damaged=False, work="W0"),
    }
    labels = JunkLabels(codebook_sha256=labels.codebook_sha256, items=labels.items | others)

    drawn = script.draw_damage_check(labels, script.SEED)

    assert not {entry["id"] for entry in drawn} & {"X0001", "X0002", "X0003", "X0004"}
    works = [labels.items[entry["id"]].work_id for entry in drawn]
    assert len(works) == len(set(works))


def test_the_draw_refuses_a_decade_with_too_few_items() -> None:
    with pytest.raises(SystemExit, match="1950s have 2 damaged items, not 3"):
        script.draw_damage_check(build_labels(per_group=2), script.SEED)


def test_the_score_counts_the_answers_that_agree_with_the_judges_marks() -> None:
    drawn = script.draw_damage_check(build_labels(), script.SEED)
    author = {entry["id"]: entry["group"] for entry in drawn}
    damaged = [entry["id"] for entry in drawn if entry["group"] == "damaged"]
    clean = [entry["id"] for entry in drawn if entry["group"] == "clean"]
    author |= {damaged[0]: "clean", damaged[1]: "unsure", clean[0]: "damaged"}

    score = script.score_damage_check(drawn, author)

    assert score["items"] == 40
    assert score["agree"] == 37
    assert score["unsure"] == 1
    assert score["groups"] == {
        "damaged": {"items": 20, "agree": 18},
        "clean": {"items": 20, "agree": 19},
    }
    assert score["meets_bar"] is True
    assert score["disagreements"] == sorted([damaged[0], damaged[1], clean[0]])


def test_the_score_falls_under_the_bar_below_thirty_two() -> None:
    drawn = script.draw_damage_check(build_labels(), script.SEED)
    author = {entry["id"]: entry["group"] for entry in drawn}
    author |= {entry["id"]: "unsure" for entry in drawn[:9]}

    score = script.score_damage_check(drawn, author)

    assert score["agree"] == 31
    assert score["meets_bar"] is False


def test_the_score_refuses_answers_on_other_items_or_unknown_answers() -> None:
    drawn = script.draw_damage_check(build_labels(), script.SEED)
    author = {entry["id"]: entry["group"] for entry in drawn}

    with pytest.raises(SystemExit, match="not on the drawn items"):
        script.score_damage_check(drawn, {**author, "S9999": "clean"})
    with pytest.raises(SystemExit, match="junk"):
        script.score_damage_check(drawn, {**author, drawn[0]["id"]: "junk"})


def test_the_authors_answers_are_read_from_the_pages_objects(tmp_path: Path) -> None:
    path = tmp_path / "author.json"
    answers = {"S0001": {"verdict": "damaged", "note": "glued"}, "S0002": "clean"}
    path.write_text(json.dumps(answers))

    assert script.load_author_answers(path) == {"S0001": "damaged", "S0002": "clean"}
    assert script.load_author_answers(tmp_path / "missing.json") == {}
