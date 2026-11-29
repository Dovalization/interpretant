"""The download plans (`catalog/download_plans.py`): reading both folders and their rules."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from interpretant.catalog.comparisons import Comparison
from interpretant.catalog.config import CatalogConfig, read_catalog
from interpretant.catalog.download_plans import (
    COLUMNS,
    DownloadRow,
    find_missing_cells,
    load_download_plans,
)
from interpretant.catalog.words import Word

REPOSITORY = Path(__file__).resolve().parents[1]
SEALED = "held-out:0123456789ab"
FIELDS = ("ai", "psychology")
DECADES = (1990, 2000, 2010, 2020)
WORDS = [
    Word(lemma="attention", pos=("NOUN",), match="lemma", held_out=False),
    Word(lemma="secret", pos=("NOUN",), match="lemma", held_out=True, sealed_name=SEALED),
]


def row(word: str = "attention", field: str = "ai", decade: str = "2010") -> list[str]:
    return [word, field, decade, "year", "100", "250", "under the floor"]


def write_plan(folder: Path, name: str, rows: list[list[str]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["# a plan", "\t".join(COLUMNS), *("\t".join(cells) for cells in rows)]
    (folder / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def catalog(tmp_path: Path) -> CatalogConfig:
    shutil.copy(REPOSITORY / "catalog.yaml", tmp_path / "catalog.yaml")
    return read_catalog(tmp_path / "catalog.yaml")


def load(catalog: CatalogConfig) -> list[DownloadRow]:
    return load_download_plans(catalog, WORDS, fields=FIELDS, decades=DECADES)


def test_both_folders_are_read_and_the_held_out_one_may_be_missing(catalog: CatalogConfig) -> None:
    write_plan(
        catalog.download_plans.path, "2026-11-29.tsv", [row(decade="2010"), row(decade="2020")]
    )

    assert [(item.word, item.decade, item.by, item.sample) for item in load(catalog)] == [
        ("attention", 2010, "year", 250),
        ("attention", 2020, "year", 250),
    ]

    write_plan(
        catalog.held_out_download_plans.path,
        "2026-11-29.tsv",
        [row("secret", "psychology", "1990")],
    )
    assert [item.word for item in load(catalog)] == ["attention", "attention", "secret"]


@pytest.mark.parametrize(
    ("folder", "cells", "message"),
    [
        ("development", row("memory"), "not in the word table"),
        ("development", row("secret"), "a held-out word in a development plan"),
        ("held_out", row(), "a development word in a held-out plan"),
        ("development", row(field="sociology"), "not a field of the corpus"),
        ("development", row(decade="2030"), "not a decade of the corpus"),
    ],
)
def test_a_row_breaking_a_rule_is_refused(
    catalog: CatalogConfig, folder: str, cells: list[str], message: str
) -> None:
    path = (
        catalog.download_plans.path
        if folder == "development"
        else catalog.held_out_download_plans.path
    )
    write_plan(path, "2026-11-29.tsv", [cells])

    with pytest.raises(ValueError, match=message):
        load(catalog)


def test_an_error_names_a_held_out_word_only_by_its_token(catalog: CatalogConfig) -> None:
    write_plan(catalog.download_plans.path, "2026-11-29.tsv", [row("secret")])

    with pytest.raises(ValueError) as error:
        load(catalog)
    assert "secret" not in str(error.value)
    assert "h-0123456789ab" in str(error.value)


def test_a_cell_planned_twice_is_refused(catalog: CatalogConfig) -> None:
    write_plan(catalog.download_plans.path, "2026-11-29.tsv", [row()])
    write_plan(catalog.download_plans.path, "2026-12-01.tsv", [row()])

    with pytest.raises(ValueError, match="planned twice"):
        load(catalog)


def test_a_downloaded_word_must_be_planned_in_every_comparison_cell() -> None:
    comparisons = [
        Comparison(
            comparison="attention-ai-2010",
            target="attention",
            field="ai",
            early=2010,
            late=2020,
            n=500,
            purpose="documented_change",
            evidence="a source",
        ),
        Comparison(
            comparison="attention-psychology-2010",
            target="attention",
            field="psychology",
            early=2010,
            late=2020,
            n=500,
            purpose="stable_check",
            evidence="quiet",
        ),
    ]
    fields = ["ai", "psychology"]
    rows = [
        DownloadRow.model_validate(dict(zip(COLUMNS, row(decade=decade), strict=True)))
        for decade in ("2010", "2020")
    ]

    assert find_missing_cells(rows, comparisons, fields=fields) == [
        ("attention-psychology-2010", "psychology", 2010),
        ("attention-psychology-2010", "psychology", 2020),
    ]
    assert find_missing_cells([], comparisons, fields=fields) == []


def test_a_downloaded_word_over_all_fields_must_be_planned_in_every_cell_of_both_periods() -> None:
    wide = Comparison(
        comparison="attention-all-2000",
        target="attention",
        field="all",
        early="1990-2000",
        late=2010,
        n=120,
        purpose="exploratory",
        evidence="a wide window",
    )
    rows = [DownloadRow.model_validate(dict(zip(COLUMNS, row(decade="2010"), strict=True)))]

    assert find_missing_cells(rows, [wide], fields=["ai", "psychology"]) == [
        ("attention-all-2000", "ai", 1990),
        ("attention-all-2000", "ai", 2000),
        ("attention-all-2000", "psychology", 1990),
        ("attention-all-2000", "psychology", 2000),
        ("attention-all-2000", "psychology", 2010),
    ]
