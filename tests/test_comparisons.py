"""The comparisons (`catalog/comparisons.py`): reading both files and the table's rules."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from pydantic import ValidationError

from interpretant.catalog.comparisons import (
    COLUMNS,
    Comparison,
    build_comparison_id,
    check_comparisons,
    load_comparisons,
)
from interpretant.catalog.config import CatalogConfig, read_catalog
from interpretant.catalog.words import Word, load_words
from interpretant.pipelines.params import CorpusSelection

REPOSITORY = Path(__file__).resolve().parents[1]
SEALED = "held-out:0123456789ab"
FIELDS = ("ai", "psychology")
DECADES = (1990, 2000, 2010, 2020)
WORDS = [
    Word(lemma="attention", pos=("NOUN",), match="lemma", held_out=False),
    Word(lemma="network", pos=("NOUN",), match="lemma", held_out=True, sealed_name=SEALED),
]


def build(**changes: object) -> Comparison:
    values: dict[str, object] = {
        "comparison": "attention-ai-2010",
        "target": "attention",
        "field": "ai",
        "early": 2010,
        "late": 2020,
        "purpose": "documented_change",
        "evidence": "a source",
    }
    return Comparison.model_validate(values | changes)


def check(*comparisons: Comparison) -> None:
    check_comparisons(comparisons, WORDS, fields=FIELDS, decades=DECADES)


def write_table(path: Path, rows: list[list[str]]) -> None:
    lines = ["# a comment", "\t".join(COLUMNS), *("\t".join(row) for row in rows)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def catalog(tmp_path: Path) -> CatalogConfig:
    shutil.copy(REPOSITORY / "catalog.yaml", tmp_path / "catalog.yaml")
    catalog = read_catalog(tmp_path / "catalog.yaml")
    catalog.comparisons.path.parent.mkdir(parents=True, exist_ok=True)
    return catalog


def test_both_files_are_read_development_first(catalog: CatalogConfig) -> None:
    write_table(
        catalog.comparisons.path,
        [["attention-ai-2010", "attention", "ai", "2010", "2020", "documented_change", "a source"]],
    )
    write_table(
        catalog.held_out_comparisons.path,
        [
            [
                f"{SEALED}-psychology-1990",
                "network",
                "psychology",
                "1990",
                "2000",
                "held_out_change",
                "arrival 2000",
            ]
        ],
    )

    comparisons = load_comparisons(catalog, WORDS, fields=FIELDS, decades=DECADES)

    assert [comparison.comparison for comparison in comparisons] == [
        "attention-ai-2010",
        f"{SEALED}-psychology-1990",
    ]
    assert [comparison.is_held_out for comparison in comparisons] == [False, True]
    assert comparisons[1].decades == (1990, 2000)


def test_the_held_out_file_is_required(catalog: CatalogConfig) -> None:
    write_table(catalog.comparisons.path, [])

    with pytest.raises(FileNotFoundError, match="tracked by DVC"):
        load_comparisons(catalog, WORDS, fields=FIELDS, decades=DECADES)


def test_a_file_with_other_columns_is_refused(catalog: CatalogConfig) -> None:
    catalog.comparisons.path.write_text("comparison\ttarget\n")
    write_table(catalog.held_out_comparisons.path, [])

    with pytest.raises(ValueError, match="expected the columns"):
        load_comparisons(catalog, WORDS, fields=FIELDS, decades=DECADES)


def test_a_valid_table_passes() -> None:
    check(
        build(),
        build(comparison="attention-psychology-2010", field="psychology", purpose="stable_check"),
        build(
            comparison=f"{SEALED}-ai-1990",
            target="network",
            early=1990,
            late=2000,
            purpose="held_out_stable",
        ),
    )


@pytest.mark.parametrize(
    ("comparison", "message"),
    [
        (build(target="memory", comparison="memory-ai-2010"), "not a word of the table"),
        (build(purpose="held_out_change"), "a development word with the purpose held_out_change"),
        (
            build(comparison=f"{SEALED}-ai-2010", target="network"),
            "a held-out word with the purpose documented_change",
        ),
        (build(comparison="attention-ai-2000"), "the id is not"),
        (
            build(comparison="network-ai-2010", target="network", purpose="held_out_change"),
            "the id is not",
        ),
        (build(comparison="attention-sociology-2010", field="sociology"), "not a field"),
        (build(late=2030), "not one of the corpus's"),
        (build(comparison="attention-ai-2020", early=2020, late=2010), "does not come before"),
    ],
)
def test_a_comparison_breaking_a_rule_is_refused(comparison: Comparison, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        check(comparison)


def test_an_id_may_appear_once() -> None:
    with pytest.raises(ValueError, match="appears twice"):
        check(build(), build(purpose="stable_check"))


def test_an_unknown_purpose_is_refused() -> None:
    with pytest.raises(ValidationError):
        build(purpose="hunch")


def test_the_id_is_name_field_and_early_decade() -> None:
    assert build_comparison_id(SEALED, "ai", 1990) == f"{SEALED}-ai-1990"


def test_the_committed_comparisons_keep_the_rules() -> None:
    catalog = read_catalog(REPOSITORY / "catalog.yaml")
    if not catalog.held_out_words.path.exists():
        pytest.skip("the held-out words come from DVC")
    corpus = CorpusSelection()
    words = load_words(catalog)
    development = [
        Comparison.model_validate(dict(zip(COLUMNS, line.rstrip("\n").split("\t"), strict=True)))
        for line in catalog.comparisons.path.read_text(encoding="utf-8").splitlines(keepends=True)
        if not line.startswith("#") and not line.startswith("comparison\t")
    ]

    check_comparisons(development, words, fields=corpus.fields, decades=corpus.decades)
    assert len(development) == 11
    assert not any(comparison.is_held_out for comparison in development)
