"""The corpus stages with a word download (decision agenda 4.8): the regular parts stay as they
were, and the download's parts go through the same stages on their own."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from interpretant.catalog.abstracts import load_annotated_abstracts
from interpretant.catalog.config import CatalogConfig, read_catalog
from interpretant.catalog.languages import load_sentence_languages
from interpretant.catalog.repaired_texts import load_repaired_texts
from tests.corpus_catalog import (
    PARAGRAPH,
    SHARED,
    prepare_annotated_corpus,
    write_corpus_catalog,
    write_raw_cell,
)

REGULAR_PARTS = ["ai_2010", "compsci_2010"]
# Work 1 is also a regular work; work 21 is downloaded for two fields; work 22 is too short
DOWNLOADS = {
    ("ai", 2010): [(1, SHARED, 2012), (21, PARAGRAPH, 2013), (22, "Short note here.", 2012)],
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
    assert with_downloads.abstract_count == alone.abstract_count + 3


def test_a_downloads_parts_are_cleaned_on_their_own_under_its_source(catalog_file: Path) -> None:
    catalog = read_catalog(catalog_file)
    write_downloads(catalog_file)

    prepare_annotated_corpus(catalog)

    downloaded = load_annotated_abstracts(catalog, DOWNLOAD_PARTS)
    first = downloaded["ai_2010.attention"].sort("work_id")
    assert first["work_id"].str.extract(r"W(\d+)$").to_list() == ["1", "21", "22"]
    assert set(first["source"]) == {"download:attention"}
    # Work 21 was downloaded for both fields: one record, in its first field's part
    assert first.filter(pl.col("work_id").str.ends_with("W21"))["fields"].to_list() == [
        ["ai", "compsci"]
    ]
    assert downloaded["compsci_2010.attention"].is_empty()
    # The keeping rules apply to a download as to a regular part
    short = first.filter(pl.col("work_id").str.ends_with("W22"))
    assert short["dropped_reason"].to_list() != [None]
