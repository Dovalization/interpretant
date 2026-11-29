"""The OCR check's test (`scripts/review/score_damage_check.py`): its usages, figures and guards."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import polars as pl
import pytest

from interpretant.catalog.junk_gate import JunkLabel, JunkLabels
from interpretant.pipelines.preregistration import PreregistrationError

REPOSITORY = Path(__file__).resolve().parents[1]
SEALED = "held-out:0123456789ab"
LEMMAS = {"attention": "attention", SEALED: "network"}


def load_script() -> ModuleType:
    """The test's script as a module."""
    path = REPOSITORY / "scripts" / "review" / "score_damage_check.py"
    spec = importlib.util.spec_from_file_location("score_damage_check_script", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["score_damage_check_script"] = module
    spec.loader.exec_module(module)
    return module


script = load_script()


def build_label(number: int, item_set: str, *, damaged: bool, word: str = "attention") -> JunkLabel:
    return JunkLabel(
        set=item_set,
        stratum="list_like" if item_set == "enrichment" else None,
        work_id=f"https://openalex.org/W{number}",
        part="ai_1990",
        decade=1990,
        word=word,
        content_key=f"key{number}",
        verdict="abstract",
        kind="none",
        sentence="own",
        damaged="yes" if damaged else "no",
    )


def build_usages(rows: list[tuple[int, bool, float, bool, float | None]]) -> pl.DataFrame:
    """Usages from (decade, damaged, probability, flagged, first score) rows."""
    return pl.DataFrame(
        rows,
        schema={
            "decade": pl.Int64(),
            "is_damaged": pl.Boolean(),
            "damage_probability": pl.Float64(),
            "ocr_heavy": pl.Boolean(),
            "first_score": pl.Float64(),
        },
        orient="row",
    )


def write_author_check(root: Path, *, agree: int | None) -> None:
    folder = root / script.GATE_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    check: dict[str, object] = {"seed": 1, "items": []}
    if agree is not None:
        check["author"] = {"items": 40, "agree": agree, "bar": 32, "meets_bar": agree >= 32}
    (root / script.AUTHOR_CHECK).write_text(json.dumps(check))


def test_the_tests_usages_are_the_confirmation_samples_outside_l_and_e() -> None:
    labels = JunkLabels(
        codebook_sha256="c" * 64,
        items={
            "S0001": build_label(1, "labelled", damaged=True),
            "E0001": build_label(2, "enrichment", damaged=False),
            "C0001": build_label(3, "confirmation", damaged=True),
            "C0002": build_label(4, "confirmation", damaged=False, word=SEALED),
            # Another usage of a work that is in L
            "C0003": build_label(1, "confirmation", damaged=True),
        },
    )

    usages = script.find_test_usages(labels, LEMMAS)

    assert usages.sort("work_id").rows() == [
        ("https://openalex.org/W3", "attention", "key3", 1990, True),
        ("https://openalex.org/W4", "network", "key4", 1990, False),
    ]


def test_the_score_reads_the_areas_against_their_bars_and_what_the_cut_flags() -> None:
    usages = build_usages(
        [
            (1950, True, 0.9, True, 0.2),
            (1950, True, 0.7, True, None),
            (1950, False, 0.8, True, 0.0),
            (1950, False, 0.1, False, 0.0),
            (1960, True, 0.6, True, 0.1),
            (1960, False, 0.2, False, 0.3),
            (1960, False, 0.3, False, 0.0),
            (1960, False, 0.4, False, 0.0),
        ]
    )

    score = script.score_check(usages)

    assert (score["usages"], score["damaged"]) == (8, 3)
    # Of the 15 damaged-undamaged pairs, only 0.7 and 0.6 against 0.8 are out of order
    assert score["auc"] == pytest.approx(13 / 15, abs=1e-4)
    # 1950: 3 of 4 pairs in order, 2 damaged; 1960: all in order, 1 damaged
    assert score["auc_inside_decades"] == pytest.approx((0.75 * 2 + 1.0) / 3, abs=1e-4)
    assert score["passes"] is True
    assert score["at_the_cut"] == {
        "flagged": 4,
        "flagged_share": 0.5,
        "sensitivity": 1.0,
        "specificity": 0.8,
        "damaged_share_of_flagged": 0.75,
    }
    assert score["by_decade"]["1950"] == {"usages": 4, "damaged": 2, "flagged_share": 0.75}
    assert score["by_decade"]["1960"] == {"usages": 4, "damaged": 1, "flagged_share": 0.25}
    assert score["first_score"]["usages_with_a_score"] == 7


def test_the_test_fails_under_either_bar() -> None:
    usages = build_usages(
        [
            (1950, True, 0.2, False, 0.0),
            (1950, False, 0.9, True, 0.1),
            (1960, True, 0.3, False, 0.0),
            (1960, False, 0.8, True, 0.2),
        ]
    )

    assert script.score_check(usages)["passes"] is False


def test_the_test_needs_both_damaged_and_undamaged_usages() -> None:
    with pytest.raises(SystemExit, match="both"):
        script.score_check(build_usages([(1950, True, 0.9, True, 0.1)]))


def test_the_test_is_read_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(script, "check_scoring", lambda *arguments: None)
    write_author_check(tmp_path, agree=38)
    (tmp_path / script.RESULT).write_text("{}")

    with pytest.raises(SystemExit, match="read once"):
        script.check_preregistration(tmp_path, "abc", decided=False)


def test_a_checkout_that_does_not_keep_the_revision_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*arguments: object) -> None:
        raise PreregistrationError("the amendment abc doesn't come before HEAD")

    monkeypatch.setattr(script, "check_scoring", refuse)
    write_author_check(tmp_path, agree=38)

    with pytest.raises(SystemExit, match="doesn't come before HEAD"):
        script.check_preregistration(tmp_path, "abc", decided=False)


def test_the_test_waits_for_the_authors_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(script, "check_scoring", lambda *arguments: None)

    with pytest.raises(SystemExit, match="not scored yet"):
        script.check_preregistration(tmp_path, "abc", decided=False)
    write_author_check(tmp_path, agree=None)
    with pytest.raises(SystemExit, match="not scored yet"):
        script.check_preregistration(tmp_path, "abc", decided=False)


def test_under_the_authors_bar_the_test_needs_the_authors_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(script, "check_scoring", lambda *arguments: None)
    write_author_check(tmp_path, agree=30)

    with pytest.raises(SystemExit, match="30 of 40 marks, under the bar of 32"):
        script.check_preregistration(tmp_path, "abc", decided=False)
    script.check_preregistration(tmp_path, "abc", decided=True)
    write_author_check(tmp_path, agree=36)
    script.check_preregistration(tmp_path, "abc", decided=False)
