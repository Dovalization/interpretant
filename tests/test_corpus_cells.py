"""The corpus stages' cells and works (`pipelines/corpus.py`): regular samples and downloads."""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from interpretant.catalog.config import CatalogConfig, read_catalog
from interpretant.catalog.raw import RawCell
from interpretant.pipelines.corpus import (
    abstract_part,
    corpus_cells,
    corpus_parts,
    download_cells,
    load_corpus_works,
    load_download_works,
    works_by_part,
)
from interpretant.pipelines.progress import SILENT
from tests.corpus_catalog import PARAGRAPH, SELECTION, SHARED, write_corpus_catalog, write_raw_cell


@pytest.fixture
def catalog_file(tmp_path: Path) -> Path:
    return write_corpus_catalog(tmp_path)


def write_downloads(catalog_file: Path) -> CatalogConfig:
    """Work 11 is downloaded for *attention* in two fields and for *embedding*; work 1 is also a
    regular work; the 2020s cell is outside the selection."""
    write_raw_cell(
        catalog_file, "ai", 2010, [(11, PARAGRAPH, 2012), (1, SHARED, 2012)], token="attention"
    )
    write_raw_cell(catalog_file, "compsci", 2010, [(11, PARAGRAPH, 2012)], token="attention")
    write_raw_cell(catalog_file, "ai", 2010, [(11, PARAGRAPH, 2012)], token="embedding")
    write_raw_cell(catalog_file, "ai", 2020, [(12, SHARED, 2021)], token="attention")
    return read_catalog(catalog_file)


def test_no_download_cell_before_a_download(catalog_file: Path) -> None:
    catalog = read_catalog(catalog_file)

    assert download_cells(catalog, SELECTION) == []
    assert load_download_works(catalog, [], SILENT) == []


def test_download_cells_are_listed_apart_from_the_regular_ones(catalog_file: Path) -> None:
    catalog = write_downloads(catalog_file)

    downloads = download_cells(catalog, SELECTION)

    assert downloads == [
        RawCell("ai", 2010, "attention"),
        RawCell("ai", 2010, "embedding"),
        RawCell("compsci", 2010, "attention"),
    ]
    assert corpus_parts(downloads) == [
        "ai_2010.attention",
        "ai_2010.embedding",
        "compsci_2010.attention",
    ]
    regular = corpus_cells(catalog, SELECTION)
    assert regular == [RawCell("ai", 2010), RawCell("compsci", 2010)]
    assert corpus_parts(regular) == ["ai_2010", "compsci_2010"]


def test_a_words_cells_are_merged_and_each_word_keeps_its_own_records(catalog_file: Path) -> None:
    catalog = write_downloads(catalog_file)

    works = load_download_works(catalog, download_cells(catalog, SELECTION), SILENT)

    assert [(work.work_id[-3:], work.source, work.fields) for work in works] == [
        ("W11", "download:attention", ("ai", "compsci")),
        ("/W1", "download:attention", ("ai",)),
        ("W11", "download:embedding", ("ai",)),
    ]
    assert {part: len(rows) for part, rows in works_by_part(works).items()} == {
        "ai_2010.attention": 2,
        "ai_2010.embedding": 1,
    }


def test_a_regular_work_keeps_its_part_and_its_download_copy_another(catalog_file: Path) -> None:
    catalog = write_downloads(catalog_file)
    regular = load_corpus_works(catalog, corpus_cells(catalog, SELECTION), SILENT)
    downloads = load_download_works(catalog, download_cells(catalog, SELECTION), SILENT)

    copies = [work for work in [*regular, *downloads] if work.work_id.endswith("/W1")]

    assert [(work.source, abstract_part(work)) for work in copies] == [
        ("regular", "ai_2010"),
        ("download:attention", "ai_2010.attention"),
    ]


def test_a_download_cell_without_metadata_is_refused(catalog_file: Path) -> None:
    catalog = read_catalog(catalog_file)
    path = catalog.raw_downloads.path / "attention" / "ai" / "2010.jsonl.gz"
    path.parent.mkdir(parents=True)
    with gzip.open(path, "wt", encoding="utf-8") as cell:
        cell.write(
            '{"id": "https://openalex.org/W11", "year": 2012, "type": "article", "authors": [], '
            '"abstract": "A text."}\n'
        )

    with pytest.raises(ValueError, match="no work metadata for ai 2010"):
        load_download_works(catalog, download_cells(catalog, SELECTION), SILENT)
