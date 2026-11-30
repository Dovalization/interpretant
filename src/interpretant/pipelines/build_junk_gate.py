"""The junk gate's stage (`docs/junk_gate.md`): the records' calls, the OCR scores and the screen.

Worker processes read the corpus part by part twice. First they count, for each lower-case word,
the kept works whose kept text holds it: a word in enough of them is known. Then they list each
record behind a drawn usage (its decade and fields) and describe each drawn usage (its sentence's
unknown words, the target left out). Each record's call is the two decision models' agreement
(the deviation of 2026-11-28): their probabilities come from ``score_records``
(``record_decisions``), and each model's cut-offs are set on L's records, in folds by source (the
OpenAlex staging table's ISSN-L or source name), against the judges' labels (``junk_labels``). L's
records are called by their own fold's cut-offs, every other record by the cut-offs set on all of
L. The screen flags the cells with more drawn usages from records called junk than their decade's
rate gives by chance. The metrics name words by their reported names only.

All of this reads the regular samples alone, so a word download changes none of it (step 8; the
amendment of 2026-11-29). The downloads get tables of their own: each record behind a download's
drawn usage keeps the call it has as a record of the regular samples, or is called by the cut-offs
set on all of L, and each downloaded word and decade is a cell screened against the regular
samples' decade rate.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from pydantic import Field
from pydantic_settings import SettingsConfigDict

from interpretant.catalog.abstracts import abstracts_parts, load_abstracts_part
from interpretant.catalog.config import CatalogConfig
from interpretant.catalog.junk_gate import JunkLabels, load_junk_labels
from interpretant.catalog.junk_gate_tables import (
    JUNK_SCORES_COLUMNS,
    save_download_junk_cells,
    save_download_junk_scores,
    save_junk_cells,
    save_junk_gate_metrics,
    save_junk_scores,
    save_usage_ocr_scores,
)
from interpretant.catalog.parts import parse_part
from interpretant.catalog.record_decisions import load_decisions
from interpretant.catalog.staging import load_staging_table
from interpretant.catalog.usages import load_usages_part
from interpretant.catalog.words import Word, load_words
from interpretant.corpus.removals import kept_text
from interpretant.pipelines.params import DecisionSettings, ParamsSettings
from interpretant.pipelines.progress import SILENT, Progress
from interpretant.pipelines.workers import map_parts, worker_pool
from interpretant.review.junk_calls import (
    SENSITIVITY_BAR,
    SPECIFICITY_BAR,
    CallQuality,
    CutOffs,
    Rate,
    build_folds,
    build_record_labels,
    build_sources,
    call_by_agreement,
    compute_corrections,
    compute_false_alarms,
    compute_quality,
    compute_rate,
    set_cut_offs,
)
from interpretant.review.junk_gate import parse_removals
from interpretant.review.junk_rules import screen_cells
from interpretant.review.ocr_damage import (
    AUC_BAR,
    build_corpus_words,
    compute_ocr_check,
    count_document_frequencies,
    count_unknown_words,
    find_lower_case_words,
)

# The usages table's columns a drawn usage is described from
_USAGE_COLUMNS = [
    "work_id",
    "word",
    "content_key",
    "sentence_start",
    "sentence_end",
    "target_start",
    "target_end",
    "drawn",
]
# The OCR scores' table's columns, from the described usages
_USAGE_OCR_COLUMNS = ["work_id", "word", "content_key", "ocr_unknown_share", "ocr_words"]
_RECORDS_SCHEMA = pl.Schema(
    {"work_id": pl.String(), "decade": pl.Int64(), "fields": pl.List(pl.String())}
)
# The agreement rule's name in the metrics
_RULE = "junk when both decision models call it junk"
_USAGES_SCHEMA = pl.Schema(
    {
        "work_id": pl.String(),
        "word": pl.String(),
        "content_key": pl.String(),
        "decade": pl.Int64(),
        "ocr_unknown": pl.Int64(),
        "ocr_words": pl.Int64(),
    }
)


class ScreenSettings(ParamsSettings):
    """The ``junk_gate.screen`` section of ``params.yaml``: which cells are gated and flagged."""

    model_config = SettingsConfigDict(yaml_config_section="junk_gate.screen")

    min_drawn_usages: int = Field(gt=0)
    alpha: float = Field(gt=0, lt=1)


class OcrSettings(ParamsSettings):
    """The ``junk_gate.ocr`` section of ``params.yaml``: the words read and which are known."""

    model_config = SettingsConfigDict(yaml_config_section="junk_gate.ocr")

    min_letters: int = Field(gt=0)
    min_words: int = Field(gt=0)
    min_known_works: int = Field(gt=0)


@dataclass(frozen=True)
class WordCountJob:
    """What a worker counting one part's words needs (picklable)."""

    catalog: CatalogConfig
    min_letters: int


@dataclass(frozen=True)
class DescribeJob:
    """What a worker describing one part's records and drawn usages needs (picklable)."""

    catalog: CatalogConfig
    corpus_words: frozenset[str]
    min_letters: int


@dataclass(frozen=True)
class PartDescription:
    """One part's records behind drawn usages, and its drawn usages' unknown words."""

    records: pl.DataFrame
    usages: pl.DataFrame


@dataclass(frozen=True)
class Calls:
    """Every record's call by the agreement rule, its fold, and each model's cut-offs."""

    scores: pl.DataFrame
    screen_cut_offs: CutOffs
    confirm_cut_offs: CutOffs


@dataclass(frozen=True)
class DownloadScreen:
    """The downloads' records with their calls, their drawn usages' count, and their cells."""

    scores: pl.DataFrame
    usage_count: int
    cells: pl.DataFrame


@dataclass(frozen=True)
class JunkGateResult:
    """What the stage wrote: its records and usages, the call's quality and the screen.

    The counts are the regular samples'; ``download_record_count`` and the two after it are the
    word downloads'.
    """

    record_count: int
    usage_count: int
    labelled_count: int
    quality: CallQuality
    gated_count: int
    flagged_count: int
    download_record_count: int
    download_gated_count: int
    download_flagged_count: int


def build_junk_gate(
    catalog: CatalogConfig,
    decision: DecisionSettings,
    screen: ScreenSettings,
    ocr: OcrSettings,
    *,
    process_count: int,
    progress: Progress = SILENT,
) -> JunkGateResult:
    """Call every record behind a drawn usage, score every drawn usage, screen the cells, write all.

    The regular samples' tables and metrics are built from the regular parts alone; the word
    downloads' records and cells are written beside them.

    Raises:
        FileNotFoundError: if the abstracts table has no regular part, or an input is missing.
        ValueError: if a record behind a drawn usage lacks its text or its screening score, one
            of L's records or a record the screening model could call junk lacks its confirming
            score, or a labelled usage is not a drawn usage of the table.
    """
    every_part = abstracts_parts(catalog)
    parts = [part for part in every_part if not parse_part(part).is_download]
    download_parts = [part for part in every_part if parse_part(part).is_download]
    if not parts:
        raise FileNotFoundError(f"no part of the abstracts table under {catalog.abstracts.path}")
    words = {word.lemma: word for word in load_words(catalog)}
    labels = load_junk_labels(catalog)
    records, usages = describe_corpus(
        catalog, parts, ocr, process_count=process_count, progress=progress
    )
    record_labels = build_record_labels(labels)
    labelled = find_labelled_rows(records, record_labels.table)
    progress.stage("calling the records and screening the cells")
    root = catalog.record_decisions.path
    screen_decisions = load_decisions(root, "screen")
    confirm_decisions = load_decisions(root, "confirm")
    calls = build_calls(
        records,
        labelled,
        build_sources(load_sources(catalog, records)),
        screen_decisions,
        confirm_decisions,
        decision,
    )
    scores = calls.scores
    cells = screen_cells(
        usages.join(scores.select("work_id", "predicted_junk"), on="work_id"),
        min_drawn_usages=screen.min_drawn_usages,
        alpha=screen.alpha,
    )
    held_out = labelled.filter("in_labelled_sample").join(
        scores.select("work_id", "predicted_junk"), on="work_id"
    )
    quality = compute_quality(held_out["is_junk"].to_numpy(), held_out["predicted_junk"].to_numpy())
    items = build_labelled_items(labels, words, usages, scores)
    metrics = {
        "records": _count_records(scores, record_labels.disagreeing_count, labelled),
        "usages": _count_usages(usages, cells),
        "predictor": _report_predictor(quality, calls, decision, records, held_out, items),
        "ocr": _report_ocr(items),
        "cells": _report_cells(cells, words),
    }
    downloads = screen_downloads(
        catalog, download_parts, calls, cells, screen_decisions, confirm_decisions, screen
    )
    if download_parts:
        metrics["downloads"] = _report_downloads(downloads, scores, words)
    progress.stage("writing the tables")
    save_junk_scores(catalog, scores)
    save_usage_ocr_scores(catalog, usages.select(_USAGE_OCR_COLUMNS))
    save_junk_cells(catalog, cells)
    save_download_junk_scores(catalog, downloads.scores)
    save_download_junk_cells(catalog, downloads.cells)
    save_junk_gate_metrics(catalog, metrics)
    return JunkGateResult(
        record_count=records.height,
        usage_count=usages.height,
        labelled_count=held_out.height,
        quality=quality,
        gated_count=int(cells["gated"].sum()),
        flagged_count=int(cells["flagged"].sum()),
        download_record_count=downloads.scores.height,
        download_gated_count=int(downloads.cells["gated"].sum()),
        download_flagged_count=int(downloads.cells["flagged"].sum()),
    )


def screen_downloads(
    catalog: CatalogConfig,
    parts: Sequence[str],
    calls: Calls,
    regular_cells: pl.DataFrame,
    screen: pl.DataFrame,
    confirm: pl.DataFrame,
    settings: ScreenSettings,
) -> DownloadScreen:
    """The word downloads' records with their calls, and their cells screened.

    ``parts`` are the download parts. A cell is a downloaded word in a decade, over that word's
    download cells; its rate q is the decade's in the regular samples (``regular_cells``).

    Raises:
        ValueError: if a download record has no screening score, one the screening model could
            call junk has no confirming score, or a download's decade has no regular rate.
    """
    drawn = [
        load_usages_part(catalog, part, ["work_id", "word", "drawn"])
        .filter("drawn")
        .select("work_id", "word", pl.lit(parse_part(part).decade, dtype=pl.Int64).alias("decade"))
        for part in parts
    ]
    usages = pl.concat(
        [
            pl.DataFrame(
                schema={"work_id": pl.String(), "word": pl.String(), "decade": pl.Int64()}
            ),
            *drawn,
        ]
    )
    scores = call_download_records(usages.select("work_id").unique(), calls, screen, confirm)
    cells = screen_cells(
        usages.join(scores.select("work_id", "predicted_junk"), on="work_id"),
        min_drawn_usages=settings.min_drawn_usages,
        alpha=settings.alpha,
        decade_rates=regular_cells.select("decade", "decade_rate").unique(),
    )
    return DownloadScreen(scores=scores, usage_count=usages.height, cells=cells)


def call_download_records(
    records: pl.DataFrame, calls: Calls, screen: pl.DataFrame, confirm: pl.DataFrame
) -> pl.DataFrame:
    """Each download record's call (``JUNK_SCORES_COLUMNS``), sorted by work id.

    A record that is also a record of the regular samples keeps its row of ``calls``. Any other
    is called junk when both models' probabilities reach the cut-offs set on all of L; it has no
    fold.

    Raises:
        ValueError: if a record has no screening score, or a record the screening model could
            call junk has no confirming score.
    """
    known = calls.scores.join(records, on="work_id", how="semi")
    joined = _join_decisions(records.join(calls.scores, on="work_id", how="anti"), screen, confirm)
    screen_probability = joined["screen_probability"].to_numpy()
    confirm_probability = joined["confirm_probability"].fill_null(np.nan).to_numpy()
    _check_confirmed(screen_probability, confirm_probability, calls.screen_cut_offs)
    predicted = call_by_agreement(
        screen_probability,
        confirm_probability,
        np.full(joined.height, -1, dtype=np.int64),
        calls.screen_cut_offs,
        calls.confirm_cut_offs,
    )
    called = joined.with_columns(
        pl.Series("predicted_junk", predicted, dtype=pl.Boolean()),
        pl.lit(None, dtype=pl.Int64).alias("fold"),
    )
    return pl.concat([known.cast(JUNK_SCORES_COLUMNS), called.cast(JUNK_SCORES_COLUMNS)]).sort(
        "work_id"
    )


def describe_corpus(
    catalog: CatalogConfig,
    parts: Sequence[str],
    settings: OcrSettings,
    *,
    process_count: int,
    progress: Progress,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Every record behind a drawn usage, described, and every drawn usage's OCR score.

    The records come one per work, sorted by work id: its decade and fields. The
    usages come sorted by work, word and content key, with their decade, unknown words, words read
    (``ocr_words``) and the share unknown (``ocr_unknown_share``, null under ``min_words``).
    """
    with worker_pool(process_count) as pool:
        progress.stage("counting the words of every kept work", total=len(parts))
        frequencies = map_parts(
            count_words_in_part,
            dict.fromkeys(parts, WordCountJob(catalog, settings.min_letters)),
            process_count=process_count,
            progress=progress,
            pool=pool,
        )
        corpus_words = build_corpus_words(frequencies.values(), min_works=settings.min_known_works)
        progress.stage("describing the records behind drawn usages", total=len(parts))
        described = map_parts(
            describe_part,
            dict.fromkeys(parts, DescribeJob(catalog, corpus_words, settings.min_letters)),
            process_count=process_count,
            progress=progress,
            pool=pool,
        )
    records = (
        pl.concat(
            [pl.DataFrame(schema=_RECORDS_SCHEMA), *(part.records for part in described.values())]
        )
        .unique("work_id", keep="first", maintain_order=True)
        .sort("work_id")
    )
    usages = (
        pl.concat(
            [pl.DataFrame(schema=_USAGES_SCHEMA), *(part.usages for part in described.values())]
        )
        .with_columns(
            pl.when(pl.col("ocr_words") >= settings.min_words)
            .then(pl.col("ocr_unknown") / pl.col("ocr_words"))
            .alias("ocr_unknown_share")
        )
        .sort("work_id", "word", "content_key")
    )
    return records, usages


def count_words_in_part(part: str, job: WordCountJob) -> pl.DataFrame:
    """For each lower-case word, the part's kept works whose kept text holds it."""
    abstracts = load_abstracts_part(
        job.catalog, part, ["text", "removals", "dropped_reason"]
    ).filter(pl.col("dropped_reason").is_null())
    texts = (
        kept_text(text, parse_removals(removals)) for text, removals, _ in abstracts.iter_rows()
    )
    return count_document_frequencies(texts, min_letters=job.min_letters)


def describe_part(part: str, job: DescribeJob) -> PartDescription:
    """One part's records behind drawn usages and its drawn usages.

    A record is its decade and fields. A usage's words are its sentence's, the removed ranges and
    the target left out, read against the corpus's known words.

    Raises:
        ValueError: if a record behind a drawn usage lacks its text.
    """
    usages = load_usages_part(job.catalog, part, _USAGE_COLUMNS).filter("drawn")
    behind = usages.select("work_id").unique()
    abstracts = load_abstracts_part(
        job.catalog, part, ["work_id", "decade", "fields", "text", "removals"]
    ).join(behind, on="work_id", how="semi")
    if abstracts.height != behind.height:
        raise ValueError(
            f"{behind.height - abstracts.height} records behind drawn usages of part {part} lack "
            "their text"
        )
    records, texts, removed, decades = [], {}, {}, {}
    for work_id, decade, fields, text, removals in abstracts.iter_rows():
        records.append((work_id, decade, fields))
        texts[work_id], decades[work_id] = text, decade
        removed[work_id] = [(removal["start"], removal["end"]) for removal in removals]
    described = []
    for work_id, word, content_key, start, end, target_start, target_end, _ in usages.iter_rows():
        sentence_words = find_lower_case_words(
            texts[work_id],
            min_letters=job.min_letters,
            within=(start, end),
            left_out=[*removed[work_id], (target_start, target_end)],
        )
        unknown = count_unknown_words(sentence_words, job.corpus_words)
        described.append(
            (work_id, word, content_key, decades[work_id], unknown, len(sentence_words))
        )
    return PartDescription(
        records=pl.DataFrame(records, schema=_RECORDS_SCHEMA, orient="row"),
        usages=pl.DataFrame(described, schema=_USAGES_SCHEMA, orient="row"),
    )


def load_sources(catalog: CatalogConfig, records: pl.DataFrame) -> pl.DataFrame:
    """Each record's ISSN-L and source name from the OpenAlex staging table, null when unknown."""
    staged = (
        load_staging_table(catalog, "openalex").select("work_id", "issn_l", "source_name").collect()
    )
    return records.select("work_id").join(staged, on="work_id", how="left").sort("work_id")


def find_labelled_rows(records: pl.DataFrame, labels: pl.DataFrame) -> pl.DataFrame:
    """Each labelled record's row among the records, with its label and set, by work id.

    Raises:
        ValueError: if a labelled record is not behind a drawn usage.
    """
    indexed = records.select("work_id").with_row_index("row")
    joined = labels.join(indexed, on="work_id", how="left").sort("work_id")
    missing = joined.filter(pl.col("row").is_null())["work_id"].to_list()
    if missing:
        raise ValueError(
            f"{len(missing)} labelled records are not behind a drawn usage, such as {missing[:3]}"
        )
    return joined


def build_calls(
    records: pl.DataFrame,
    labelled: pl.DataFrame,
    sources: Sequence[str],
    screen: pl.DataFrame,
    confirm: pl.DataFrame,
    settings: DecisionSettings,
) -> Calls:
    """Every record's call by the two models' agreement, L's by their own fold's cut-offs.

    ``records`` are sorted by work id, ``labelled`` gives each labelled record's row among them
    (``find_labelled_rows``), and ``sources`` are the records' sources in their order. Each model's
    cut-offs are set on L's records (``set_cut_offs``); a record the confirming model did not
    score has a null confirming probability and is not junk.

    Raises:
        ValueError: if a record has no screening score, or one of L's records or a record the
            screening model could call junk has no confirming score.
    """
    joined = _join_decisions(records, screen, confirm)
    screen_probability = joined["screen_probability"].to_numpy()
    confirm_probability = joined["confirm_probability"].fill_null(np.nan).to_numpy()
    in_sample = labelled.filter("in_labelled_sample")
    rows = in_sample["row"].to_numpy()
    if np.isnan(confirm_probability[rows]).any():
        raise ValueError("some of L's records have no confirming score: run score-records")
    is_junk = in_sample["is_junk"].to_numpy()
    sample_folds = build_folds([sources[row] for row in rows], folds=settings.folds, depth=0)
    cut_offs = [
        set_cut_offs(
            probability[rows],
            is_junk,
            sample_folds,
            fold_count=settings.folds,
            target=settings.specificity_target,
        )
        for probability in (screen_probability, confirm_probability)
    ]
    _check_confirmed(screen_probability, confirm_probability, cut_offs[0])
    folds = np.full(records.height, -1, dtype=np.int64)
    folds[rows] = sample_folds
    predicted = call_by_agreement(screen_probability, confirm_probability, folds, *cut_offs)
    scores = joined.with_columns(
        pl.Series("predicted_junk", predicted),
        pl.when(pl.Series(folds) >= 0).then(pl.Series(folds)).alias("fold"),
    )
    return Calls(scores=scores, screen_cut_offs=cut_offs[0], confirm_cut_offs=cut_offs[1])


def _join_decisions(
    records: pl.DataFrame, screen: pl.DataFrame, confirm: pl.DataFrame
) -> pl.DataFrame:
    """The records' two probabilities, sorted by work id; the confirming one null where unscored.

    Raises:
        ValueError: if a record has no screening score.
    """
    joined = (
        records.select("work_id")
        .join(screen.rename({"probability": "screen_probability"}), on="work_id", how="left")
        .join(confirm.rename({"probability": "confirm_probability"}), on="work_id", how="left")
        .sort("work_id")
    )
    missing = joined["screen_probability"].null_count()
    if missing:
        raise ValueError(f"{missing} records have no screening score: run score-records")
    return joined


def _check_confirmed(
    screen_probability: NDArray[np.float64],
    confirm_probability: NDArray[np.float64],
    screen_cut_offs: CutOffs,
) -> None:
    """Refuse records the screening model could call junk that the confirming model did not score.

    Raises:
        ValueError: naming how many there are.
    """
    unconfirmed = int(
        ((screen_probability >= screen_cut_offs.lowest) & np.isnan(confirm_probability)).sum()
    )
    if unconfirmed:
        raise ValueError(
            f"{unconfirmed} records the screening model could call junk have no confirming "
            "score: run score-records"
        )


def build_labelled_items(
    labels: JunkLabels, words: Mapping[str, Word], usages: pl.DataFrame, scores: pl.DataFrame
) -> pl.DataFrame:
    """L's items, each with its sentence's OCR score and its record's held-out call.

    ``is_junk_usage`` is the judges' label of the usage (verdict ``junk`` or sentence ``other``),
    ``is_damaged`` their damage mark.

    Raises:
        ValueError: if an item's usage is not a drawn usage of the table.
    """
    lemmas = {word.reported_name: lemma for lemma, word in words.items()}
    items = pl.DataFrame(
        [
            (
                label.work_id,
                lemmas.get(label.word),
                label.content_key,
                label.decade,
                label.verdict == "junk" or label.sentence == "other",
                label.damaged == "yes",
            )
            for label in labels.items.values()
            if label.set == "labelled"
        ],
        schema={
            "work_id": pl.String(),
            "word": pl.String(),
            "content_key": pl.String(),
            "decade": pl.Int64(),
            "is_junk_usage": pl.Boolean(),
            "is_damaged": pl.Boolean(),
        },
        orient="row",
    )
    matched = items.join(
        usages.select("work_id", "word", "content_key", "ocr_unknown_share"),
        on=["work_id", "word", "content_key"],
        how="inner",
    )
    if matched.height != items.height:
        raise ValueError(f"{items.height - matched.height} labelled usages are not drawn usages")
    return matched.join(scores.select("work_id", "predicted_junk"), on="work_id")


def _count_records(
    scores: pl.DataFrame, disagreeing_count: int, labelled: pl.DataFrame
) -> dict[str, int]:
    """The records behind drawn usages, those labelled in each set, and those called junk."""
    in_sample = labelled.filter("in_labelled_sample")
    enrichment = labelled.filter(~pl.col("in_labelled_sample"))
    return {
        "behind_drawn_usages": scores.height,
        "called_junk": int(scores["predicted_junk"].sum()),
        "labelled_sample": in_sample.height,
        "labelled_sample_junk": int(in_sample["is_junk"].sum()),
        "enrichment": enrichment.height,
        "enrichment_junk": int(enrichment["is_junk"].sum()),
        "with_disagreeing_items": disagreeing_count,
    }


def _count_usages(usages: pl.DataFrame, cells: pl.DataFrame) -> dict[str, int]:
    """The drawn usages, those from records called junk, and those with an OCR score."""
    return {
        "drawn": usages.height,
        "from_records_called_junk": int(cells["predicted_junk"].sum()),
        "with_ocr_score": int(usages["ocr_unknown_share"].is_not_null().sum()),
    }


def _report_predictor(
    quality: CallQuality,
    calls: Calls,
    settings: DecisionSettings,
    records: pl.DataFrame,
    held_out: pl.DataFrame,
    items: pl.DataFrame,
) -> dict[str, Any]:
    """The rule, its models and cut-offs, its quality on L, its false alarms and corrections.

    ``held_out`` holds L's records with their labels and calls, ``items`` L's usages.
    """
    described = held_out.join(records.select("work_id", "decade", "fields"), on="work_id")
    return {
        "rule": _RULE,
        "models": {"screen": settings.screen_model, "confirm": settings.confirm_model},
        "sensitivity": _format_rate(quality.sensitivity),
        "specificity": _format_rate(quality.specificity),
        "bar": {"sensitivity": SENSITIVITY_BAR, "specificity": SPECIFICITY_BAR},
        "meets_bar": quality.meets_bar,
        "cut_offs": {
            name: {
                "by_fold": {str(fold): cut for fold, cut in cut_offs.by_fold.items()},
                "final": cut_offs.final,
            }
            for name, cut_offs in (
                ("screen", calls.screen_cut_offs),
                ("confirm", calls.confirm_cut_offs),
            )
        },
        "confirmed_records": int(calls.scores["confirm_probability"].is_not_null().sum()),
        "false_alarms_by_decade": {
            decade: _format_rate(rate)
            for decade, rate in compute_false_alarms(described, "decade").items()
        },
        "false_alarms_by_field": {
            field: _format_rate(rate)
            for field, rate in compute_false_alarms(described, "fields").items()
        },
        "correction_by_decade": {
            str(decade): {
                "mean": round(difference.mean, 4),
                "interval": [round(difference.low, 4), round(difference.high, 4)],
                "items": difference.items,
            }
            for decade, difference in compute_corrections(items).items()
        },
    }


def _report_downloads(
    downloads: DownloadScreen, regular_scores: pl.DataFrame, words: Mapping[str, Word]
) -> dict[str, Any]:
    """The word downloads' records, drawn usages and cells, as the regular samples' are reported."""
    scores = downloads.scores
    return {
        "records": {
            "behind_drawn_usages": scores.height,
            "in_regular_samples": scores.join(regular_scores, on="work_id", how="semi").height,
            "called_junk": int(scores["predicted_junk"].sum()),
            "confirmed_records": int(scores["confirm_probability"].is_not_null().sum()),
        },
        "usages": {
            "drawn": downloads.usage_count,
            "from_records_called_junk": int(downloads.cells["predicted_junk"].sum()),
        },
        "cells": _report_cells(downloads.cells, words),
    }


def _report_ocr(items: pl.DataFrame) -> dict[str, Any]:
    """The OCR score against the judges' damage marks on L's sentences, and its best cut."""
    scored = items.filter(pl.col("ocr_unknown_share").is_not_null())
    counts = {
        "sentences": items.height,
        "without_score": items.height - scored.height,
        "damaged": int(scored["is_damaged"].sum()),
        "bar": AUC_BAR,
    }
    damaged = scored["is_damaged"].to_numpy()
    if damaged.all() or not damaged.any():
        return counts | {"testable": False}
    check = compute_ocr_check(scored["ocr_unknown_share"].to_numpy(), damaged)
    return counts | {
        "testable": True,
        "auc": round(check.auc, 4),
        "meets_bar": check.meets_bar,
        "best_cut": check.best_cut,
        "sensitivity": round(check.sensitivity, 4),
        "specificity": round(check.specificity, 4),
    }


def _report_cells(cells: pl.DataFrame, words: Mapping[str, Word]) -> dict[str, Any]:
    """The screen's counts and decade rates, the flagged cells, and the ungated cells' shares."""
    rates = cells.select("decade", "decade_rate").unique().sort("decade")
    flagged = cells.filter("flagged")
    ungated = cells.filter(~pl.col("gated"))
    return {
        "cells": cells.height,
        "gated": int(cells["gated"].sum()),
        "flagged": flagged.height,
        "decade_rates": {str(decade): round(rate, 4) for decade, rate in rates.iter_rows()},
        "flagged_cells": [
            {
                "word": words[row["word"]].reported_name,
                "decade": row["decade"],
                "drawn": row["drawn"],
                "predicted_junk": row["predicted_junk"],
                "tail_probability": float(f"{row['tail_probability']:.3g}"),
            }
            for row in flagged.iter_rows(named=True)
        ],
        "ungated_cells": [
            {"word": words[row["word"]].reported_name, "decade": row["decade"]}
            | _format_rate(compute_rate(row["predicted_junk"], row["drawn"]))
            for row in ungated.iter_rows(named=True)
        ],
    }


def _format_rate(rate: Rate) -> dict[str, Any]:
    return {
        "count": rate.count,
        "of": rate.total,
        "share": round(rate.share, 4),
        "interval": [round(rate.low, 4), round(rate.high, 4)],
    }
