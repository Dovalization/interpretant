"""The corpus stages with a word download (decision agenda 4.8): the regular parts stay as they
were, and the download's parts go through the same stages on their own."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from interpretant.catalog.abstracts import load_abstracts_part, load_annotated_abstracts
from interpretant.catalog.config import CatalogConfig, read_catalog
from interpretant.catalog.languages import load_sentence_languages
from interpretant.catalog.repaired_texts import load_repaired_texts
from interpretant.catalog.reports import load_corpus_metrics
from interpretant.catalog.usages import load_usages_part
from interpretant.pipelines.build_corpus import BuildCorpusSettings, build_corpus
from interpretant.pipelines.build_sentence_view import build_sentence_view
from interpretant.pipelines.build_static_view import build_static_view
from interpretant.pipelines.build_usages import UsagesSettings, build_usages
from interpretant.pipelines.report_corpus import report_corpus
from interpretant.usages.usage_selection import NAME_LABELS
from tests.corpus_catalog import (
    PARAGRAPH,
    SELECTION,
    SHARED,
    prepare_annotated_corpus,
    write_corpus_catalog,
    write_raw_cell,
)

REGULAR_PARTS = ["ai_2010", "compsci_2010"]
OWN = (
    "Recurrent networks read a sentence one word at a time and keep a hidden state that sums up "
    "what came before, which makes long sentences hard to model. Attention removes that limit by "
    "letting every position look at every other position directly. We measure how often each "
    "kind of model is named in abstracts across four decades, and we find that the newer term "
    "replaces the older one within a few years in every field we study. We close with a note on "
    "what this replacement means for studies of word senses."
)
OWN_REVISED = OWN.replace("We close with a note", "We end with a note")
# Work 1 is also a regular work, with the same text. Work 21 holds regular work 3's text and is
# downloaded for two fields. Work 22 is too short. Work 24 revises work 23's text, later.
DOWNLOADS = {
    ("ai", 2010): [
        (1, SHARED, 2012),
        (21, PARAGRAPH, 2013),
        (22, "Short note here.", 2012),
        (23, OWN, 2012),
        (24, OWN_REVISED, 2014),
    ],
    ("compsci", 2010): [(21, PARAGRAPH, 2013)],
}
DOWNLOAD_PARTS = ["ai_2010.attention", "compsci_2010.attention"]


@pytest.fixture
def catalog_file(tmp_path: Path) -> Path:
    return write_corpus_catalog(tmp_path)


def write_downloads(catalog_file: Path) -> None:
    for (field, decade), works in DOWNLOADS.items():
        write_raw_cell(catalog_file, field, decade, works, token="attention")


def read_regular(catalog: CatalogConfig) -> dict[str, list[pl.DataFrame]]:
    annotated = load_annotated_abstracts(catalog, REGULAR_PARTS)
    return {
        part: [
            annotated[part],
            load_repaired_texts(catalog, part),
            load_sentence_languages(catalog, part),
        ]
        for part in REGULAR_PARTS
    }


def test_the_stages_before_the_corpus_rules_leave_the_regular_parts_as_they_were(
    catalog_file: Path,
) -> None:
    catalog = read_catalog(catalog_file)
    alone = prepare_annotated_corpus(catalog)
    before = read_regular(catalog)
    write_downloads(catalog_file)

    with_downloads = prepare_annotated_corpus(catalog)

    after = read_regular(catalog)
    for part in REGULAR_PARTS:
        for was, now in zip(before[part], after[part], strict=True):
            assert now.equals(was)
    assert with_downloads.parts == [*REGULAR_PARTS, *DOWNLOAD_PARTS]
    assert with_downloads.abstract_count == alone.abstract_count + 5


def test_a_downloads_parts_are_cleaned_on_their_own_under_its_source(catalog_file: Path) -> None:
    catalog = read_catalog(catalog_file)
    write_downloads(catalog_file)

    prepare_annotated_corpus(catalog)

    downloaded = load_annotated_abstracts(catalog, DOWNLOAD_PARTS)
    first = downloaded["ai_2010.attention"].sort("work_id")
    assert first["work_id"].str.extract(r"W(\d+)$").to_list() == ["1", "21", "22", "23", "24"]
    assert set(first["source"]) == {"download:attention"}
    # Work 21 was downloaded for both fields: one record, in its first field's part
    assert first.filter(pl.col("work_id").str.ends_with("W21"))["fields"].to_list() == [
        ["ai", "compsci"]
    ]
    assert downloaded["compsci_2010.attention"].is_empty()
    # The keeping rules apply to a download as to a regular part
    short = first.filter(pl.col("work_id").str.ends_with("W22"))
    assert short["dropped_reason"].to_list() != [None]


def test_the_corpus_rules_leave_the_regular_parts_and_check_the_download_against_them(
    catalog_file: Path,
) -> None:
    catalog = read_catalog(catalog_file)
    prepare_annotated_corpus(catalog)
    alone = build_corpus(catalog, SELECTION, BuildCorpusSettings())
    before = {part: load_abstracts_part(catalog, part) for part in REGULAR_PARTS}
    write_downloads(catalog_file)
    prepare_annotated_corpus(catalog)

    result = build_corpus(catalog, SELECTION, BuildCorpusSettings())

    for part in REGULAR_PARTS:
        assert load_abstracts_part(catalog, part).equals(before[part])
    assert result.parts == [*REGULAR_PARTS, *DOWNLOAD_PARTS]
    assert result.abstract_count == alone.abstract_count + 5
    downloaded = load_abstracts_part(catalog, "ai_2010.attention").sort("work_id")
    numbers = downloaded["work_id"].str.extract(r"W(\d+)$").to_list()
    assert dict(zip(numbers, downloaded["dropped_reason"], strict=True)) == {
        # The regular work's own copy is kept for the downloaded word
        "1": None,
        # Regular work 3 holds this text and is kept
        "21": "near_duplicate",
        "22": "too_short",
        "23": None,
        # The download's own earlier work holds this text
        "24": "near_duplicate",
    }
    assert dict(zip(numbers, downloaded["duplicate_of"], strict=True)) == {
        "1": None,
        "21": "https://openalex.org/W3",
        "22": None,
        "23": None,
        "24": "https://openalex.org/W23",
    }
    assert set(downloaded["source"]) == {"download:attention"}
    assert load_abstracts_part(catalog, "compsci_2010.attention").is_empty()


def test_the_corpus_report_describes_the_regular_samples_alone(catalog_file: Path) -> None:
    catalog = read_catalog(catalog_file)
    prepare_annotated_corpus(catalog)
    build_corpus(catalog, SELECTION, BuildCorpusSettings())
    report_corpus(catalog)
    alone = load_corpus_metrics(catalog)
    write_downloads(catalog_file)
    prepare_annotated_corpus(catalog)
    build_corpus(catalog, SELECTION, BuildCorpusSettings())

    report_corpus(catalog)

    assert load_corpus_metrics(catalog) == alone


USAGES_SETTINGS = UsagesSettings(
    seed=7, model="en_core_web_sm", name_labels=tuple(sorted(NAME_LABELS))
)


def build_every_usage(catalog: CatalogConfig) -> list[str]:
    """Run the stages up to the usages, as ``dvc repro`` does; the parts written."""
    prepare_annotated_corpus(catalog)
    build_corpus(catalog, SELECTION, BuildCorpusSettings())
    build_sentence_view(catalog)
    build_static_view(catalog, SELECTION)
    return build_usages(catalog, SELECTION, USAGES_SETTINGS).parts


def test_a_download_part_gives_usages_of_its_own_word_and_leaves_the_regular_usages(
    catalog_file: Path,
) -> None:
    catalog = read_catalog(catalog_file)
    build_every_usage(catalog)
    before = {part: load_usages_part(catalog, part) for part in REGULAR_PARTS}
    write_downloads(catalog_file)

    parts = build_every_usage(catalog)

    assert parts == [*REGULAR_PARTS, *DOWNLOAD_PARTS]
    for part in REGULAR_PARTS:
        assert load_usages_part(catalog, part).equals(before[part])
    # The regular parts hold several words' usages, with their static tokens
    assert before["ai_2010"]["word"].n_unique() > 1
    assert before["ai_2010"]["static_token"].null_count() < before["ai_2010"].height
    downloaded = load_usages_part(catalog, "ai_2010.attention")
    # Work 23 is the download's kept work that holds the word; its other targets are left out
    assert set(downloaded["word"]) == {"attention"}
    assert set(downloaded["work_id"]) == {"https://openalex.org/W23"}
    assert downloaded["static_token"].null_count() == downloaded.height
    assert int(downloaded["drawn"].sum()) == 1
    assert load_usages_part(catalog, "compsci_2010.attention").is_empty()


def test_a_regular_work_and_its_download_copy_are_not_copies_of_each_other(
    catalog_file: Path,
) -> None:
    catalog = read_catalog(catalog_file)
    # The download holds regular work 3 itself, whose text names the word in several sentences
    write_raw_cell(catalog_file, "ai", 2010, [(3, PARAGRAPH, 2012)], token="attention")

    build_every_usage(catalog)

    regular = load_usages_part(catalog, "ai_2010").filter(pl.col("word") == "attention")
    downloaded = load_usages_part(catalog, "ai_2010.attention")
    assert downloaded.height == regular.height > 1
    assert sorted(downloaded["content_key"]) == sorted(regular["content_key"])
    assert downloaded["copy_of"].null_count() == downloaded.height
    assert regular["copy_of"].null_count() == regular.height
    assert int(downloaded["drawn"].sum()) == int(regular["drawn"].sum()) == 1


def test_a_download_part_of_no_word_of_the_table_is_refused(catalog_file: Path) -> None:
    catalog = read_catalog(catalog_file)
    write_raw_cell(catalog_file, "ai", 2010, [(23, OWN, 2012)], token="h-0123456789ab")

    with pytest.raises(ValueError, match="its token is no word of the table"):
        build_every_usage(catalog)
