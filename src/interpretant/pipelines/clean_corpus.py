"""Stage 2c of the run order (decision agenda 9.1, 2.3): the cleaning patterns and keeping rules.

Each part's cached documents are matched against the cleaning patterns, in worker processes,
with their sentence languages from stage 2b; each abstract gets its removal ranges, flags and
drop reason, and the part's rows go to the annotated table that the corpus-level rules read. The
raw cells are merged again for each work's metadata and raw text (the mojibake check reads the
raw text). Only this stage and the ones after it rerun when a pattern, a scope or a keeping
threshold changes. The word downloads' parts are cleaned like the regular ones, each on its own.
"""

from __future__ import annotations

from dataclasses import asdict
from functools import partial
from typing import Any

import polars as pl
from pydantic import Field
from pydantic_settings import SettingsConfigDict

from interpretant.catalog.abstracts import save_annotated_abstracts
from interpretant.catalog.annotations import WORK_ID, load_annotations
from interpretant.catalog.config import CatalogConfig
from interpretant.catalog.curated import CleaningPatterns, load_cleaning_patterns
from interpretant.catalog.languages import load_sentence_languages
from interpretant.catalog.schemas import ABSTRACTS_COLUMNS
from interpretant.corpus.language import SentenceLanguage
from interpretant.corpus.removals import AnnotatedAbstract, build_cleaning_pipeline, clean_abstract
from interpretant.corpus.repair import compile_signatures
from interpretant.corpus.works import RawAbstract
from interpretant.pipelines.corpus import (
    CorpusResult,
    combine_results,
    corpus_cells,
    corpus_parts,
    download_cells,
    load_corpus_works,
    load_download_works,
    summarise,
    works_by_part,
)
from interpretant.pipelines.params import CorpusSelection, ParamsSettings
from interpretant.pipelines.progress import SILENT, Progress
from interpretant.pipelines.workers import map_parts


class CleanCorpusSettings(ParamsSettings):
    """The ``clean_corpus`` section of ``params.yaml``: the keeping thresholds."""

    model_config = SettingsConfigDict(yaml_config_section="clean_corpus")

    min_english_words: int = Field(ge=1)


def clean_corpus(
    catalog: CatalogConfig,
    selection: CorpusSelection,
    settings: CleanCorpusSettings,
    *,
    process_count: int = 1,
    progress: Progress = SILENT,
) -> CorpusResult:
    """Apply the cleaning patterns and keeping rules to every part and write the annotated table.

    Raises:
        ValueError: if no raw cell matches the selection, a cell's metadata is missing, or a
            part's cache or sentence languages do not hold exactly the part's works.
        FileNotFoundError: if a part has not been annotated or its languages detected.
    """
    cells = corpus_cells(catalog, selection)
    downloads = download_cells(catalog, selection)
    abstracts = works_by_part(
        [
            *load_corpus_works(catalog, cells, progress),
            *load_download_works(catalog, downloads, progress),
        ]
    )
    patterns = load_cleaning_patterns(catalog)
    parts = corpus_parts([*cells, *downloads])
    progress.stage("cleaning the parts", total=len(parts))
    results = map_parts(
        partial(_clean_part, catalog, patterns, settings.min_english_words),
        {part: abstracts.get(part, []) for part in parts},
        process_count=process_count,
        progress=progress,
    )
    return combine_results(results.values())


def _clean_part(
    catalog: CatalogConfig,
    patterns: CleaningPatterns,
    min_english_words: int,
    part: str,
    abstracts: list[RawAbstract],
) -> CorpusResult:
    """One part's annotated rows, written to the catalog; the part's counts."""
    cleaning = build_cleaning_pipeline(patterns)
    signatures = compile_signatures(patterns.mojibake_signatures)
    languages = _languages_by_work(load_sentence_languages(catalog, part))
    by_work = {abstract.work_id: abstract for abstract in abstracts}
    rows = []
    for doc in load_annotations(catalog, part, cleaning.vocab):
        work_id = doc.user_data[WORK_ID]
        if work_id not in by_work:
            raise ValueError(f"part {part!r}: {work_id} is cached but not in the part's works")
        rows.append(
            clean_abstract(
                doc,
                by_work[work_id],
                languages.get(work_id, []),
                cleaning=cleaning,
                patterns=patterns,
                signatures=signatures,
                min_english_words=min_english_words,
            )
        )
    if len(rows) != len(by_work):
        raise ValueError(
            f"part {part!r}: {len(rows)} cached documents for {len(by_work)} works; "
            "rerun annotate-corpus"
        )
    table = _table(rows)
    save_annotated_abstracts(catalog, table, part=part)
    return summarise({part: table})


def _languages_by_work(table: pl.DataFrame) -> dict[str, list[SentenceLanguage]]:
    languages: dict[str, list[SentenceLanguage]] = {}
    for work_id, language, confidence in (
        table.sort("work_id", "start").select("work_id", "language", "confidence").iter_rows()
    ):
        languages.setdefault(work_id, []).append(SentenceLanguage(language, confidence))
    return languages


def _table(rows: list[AnnotatedAbstract]) -> pl.DataFrame:
    records: list[dict[str, Any]] = [asdict(row) for row in rows]
    return pl.DataFrame(records, schema=ABSTRACTS_COLUMNS)
