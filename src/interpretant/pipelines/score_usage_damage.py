"""Every drawn usage's sentence scored for damage by a decision model (`docs/junk_gate.md`).

The OCR check's revision. Each drawn usage's sentence is read as its record's item shows it
between the marks (its part of the kept text, ``review.junk_gate.read_kept_sentence``) and asked
the codebook's damage question alone (``judge_ollama.build_damage_question``). The model is not
trained, so no label is read while the usages are scored.

- **Resuming.** Only the usages not yet scored are asked, in chunks, and each chunk is saved as a
  part, so a stopped run resumes: the decisions persist between runs.
- **Failures.** A request that fails or answers badly is sent once more; a usage that still fails
  is left out, and the run ends with an error after its other usages, so the next run retries only
  those.
- **The manifest.** The decisions keep what they depend on (the model, the codebook's sha256, the
  question and the rendering). A different one stops the stage, which never deletes decisions.
- **The cut.** When every usage is scored, L's usages give the cut: the lowest probability where
  at least the asked share of L's usages at or above it are marked damaged
  (``review.ocr_damage.find_mostly_damaged_cut``). Every usage at or above it is OCR-heavy. The
  metrics report the detector against L's marks; the confirmation samples' marks are the
  revision's test and are never read here.
- **Word downloads** (step 8). The regular samples' parts are read first, so a usage that a
  download shares with them stays theirs. The metrics count the regular samples' usages as
  before, and the usages only the downloads hold apart.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from interpretant.catalog.abstracts import abstracts_parts, load_abstracts_part
from interpretant.catalog.config import CatalogConfig
from interpretant.catalog.junk_gate import load_junk_labels
from interpretant.catalog.parts import parse_part, sort_regular_first
from interpretant.catalog.usage_damage import (
    DAMAGE_DECISIONS_COLUMNS,
    USAGE_KEY,
    load_damage_decisions,
    read_damage_manifest,
    save_damage_detector_metrics,
    save_damage_part,
    save_usage_damage_scores,
    write_damage_manifest,
)
from interpretant.catalog.usages import load_usages_part
from interpretant.catalog.words import load_words
from interpretant.pipelines.judge_ollama import (
    DAMAGE_QUESTION,
    Clock,
    Transport,
    ask_question,
    build_damage_question,
    generate_item_answer,
    unload_model,
)
from interpretant.pipelines.params import DamageSettings
from interpretant.pipelines.progress import SILENT, Progress
from interpretant.review.junk_gate import parse_removals, read_kept_sentence
from interpretant.review.ocr_damage import DamageCheck, compute_damage_check

# What a usage's text is: its sentence's part of the kept text, with no mark
RENDERING = "review.junk_gate.read_kept_sentence"
_USAGE_COLUMNS = [*USAGE_KEY, "sentence_start", "sentence_end", "drawn"]
# Whether a usage is held by a word download alone, beside the decisions' columns
_IS_DOWNLOAD = "is_download"


class DamageScoringIncompleteError(RuntimeError):
    """Some usages failed twice; the next run scores only those."""


@dataclass(frozen=True)
class ScoreUsageDamageResult:
    """What a run did: the usages it needed and scored now, and the cut's check on L.

    ``check`` and ``ocr_heavy`` (the usages at or above the cut) are None for a trial.
    """

    needed: int
    scored: int
    check: DamageCheck | None
    ocr_heavy: int | None


def find_usages(catalog: CatalogConfig, *, limit: int | None = None) -> dict[str, pl.DataFrame]:
    """Each part's drawn usages with their sentences' spans, a usage in its first part only.

    The regular samples' parts come first, then the word downloads', so a download's part holds
    only the usages no regular part has. ``limit`` keeps only the first usages, in part then
    usage order, for a trial.

    Raises:
        FileNotFoundError: if the abstracts table has no part, or a usages part is missing.
    """
    parts = sort_regular_first(abstracts_parts(catalog))
    if not parts:
        raise FileNotFoundError(f"no part of the abstracts table under {catalog.abstracts.path}")
    usages: dict[str, pl.DataFrame] = {}
    seen = pl.DataFrame(schema={name: pl.String() for name in USAGE_KEY})
    for part in parts:
        drawn = (
            load_usages_part(catalog, part, _USAGE_COLUMNS)
            .filter("drawn")
            .drop("drawn")
            .unique(USAGE_KEY, keep="first", maintain_order=True)
            .sort(USAGE_KEY)
            .join(seen, on=USAGE_KEY, how="anti")
        )
        if limit is not None:
            drawn = drawn.head(max(0, limit - seen.height))
        usages[part] = drawn
        seen = pl.concat([seen, drawn.select(USAGE_KEY)])
    return usages


def score_usage_damage(
    catalog: CatalogConfig,
    settings: DamageSettings,
    transport: Transport,
    *,
    root: Path,
    limit: int | None = None,
    progress: Progress = SILENT,
    clock: Clock = time.monotonic,
) -> ScoreUsageDamageResult:
    """Score every drawn usage's sentence, then set the cut on L and write the scores.

    With ``limit`` (a trial), only the first usages are scored, and no cut is set or score
    written.

    Raises:
        ValueError: if the saved decisions' manifest differs from the settings, or one of L's
            usages is not a drawn usage.
        DamageScoringIncompleteError: if a usage failed twice; the other usages are saved.
    """
    codebook = settings.codebook.read_text(encoding="utf-8")
    questions = build_damage_question(codebook)
    check_manifest(root, build_manifest(settings.model, codebook))
    usages = find_usages(catalog, limit=limit)
    done = load_damage_decisions(root).select(USAGE_KEY)
    missing = {part: table.join(done, on=USAGE_KEY, how="anti") for part, table in usages.items()}
    # The label carries no colon: the dashboard reads a progress line as "<label>: done/total"
    progress.stage("scoring sentences", total=sum(table.height for table in missing.values()))

    def judge(item: dict[str, Any]) -> dict[str, Any]:
        probability = ask_question(
            transport, settings.model, item["text"], questions, settings.keep_alive
        )
        return {"probability": probability}

    scored, failed = 0, 0
    for part, table in missing.items():
        if table.is_empty():
            continue
        keys = table.select(USAGE_KEY).rows()
        sentences = read_sentences(catalog, part, table)
        for start in range(0, len(keys), settings.chunk_size):
            rows = []
            chunk = range(start, min(start + settings.chunk_size, len(keys)))
            for position in chunk:
                item = {"id": keys[position], "text": sentences[position]}
                answer, _, _ = generate_item_answer(item, judge, clock)
                if answer is None:
                    failed += 1
                else:
                    rows.append((*keys[position], answer["probability"]))
                progress.advance()
            if rows:
                save_damage_part(
                    root, pl.DataFrame(rows, schema=DAMAGE_DECISIONS_COLUMNS, orient="row")
                )
                scored += len(rows)
    if scored or failed:
        unload_model(transport, settings.model)
    needed = sum(table.height for table in usages.values())
    if failed:
        raise DamageScoringIncompleteError(f"{failed} usages failed; run again to score them")
    if limit is not None:
        return ScoreUsageDamageResult(needed=needed, scored=scored, check=None, ocr_heavy=None)
    progress.stage("setting the cut and writing the scores")
    found = pl.concat(
        [
            table.select(*USAGE_KEY, pl.lit(parse_part(part).is_download).alias(_IS_DOWNLOAD))
            for part, table in usages.items()
        ]
    )
    decisions = found.join(load_damage_decisions(root), on=USAGE_KEY, how="inner")
    check, scores, metrics = build_scores(catalog, decisions, settings)
    save_usage_damage_scores(catalog, scores)
    save_damage_detector_metrics(catalog, metrics)
    return ScoreUsageDamageResult(
        needed=needed, scored=scored, check=check, ocr_heavy=int(scores["ocr_heavy"].sum())
    )


def read_sentences(catalog: CatalogConfig, part: str, usages: pl.DataFrame) -> list[str]:
    """Each usage's sentence as its record's item shows it, in the usages' order.

    Raises:
        ValueError: if a usage's work is not in the part.
    """
    works = usages["work_id"].unique().to_list()
    abstracts = load_abstracts_part(catalog, part, ["work_id", "text", "removals"]).filter(
        pl.col("work_id").is_in(works)
    )
    records = {
        work_id: (text, parse_removals(removals))
        for work_id, text, removals in abstracts.iter_rows()
    }
    if len(records) != len(works):
        raise ValueError(f"{len(works) - len(records)} works of part {part} have no text")
    return [
        read_kept_sentence(*records[work_id], (start, end))
        for work_id, start, end in usages.select(
            "work_id", "sentence_start", "sentence_end"
        ).iter_rows()
    ]


def build_manifest(model: str, codebook: str) -> dict[str, str]:
    """What the decisions depend on."""
    return {
        "model": model,
        "codebook_sha256": hashlib.sha256(codebook.encode()).hexdigest(),
        "question": DAMAGE_QUESTION,
        "rendering": RENDERING,
    }


def check_manifest(root: Path, manifest: dict[str, str]) -> None:
    """Write the decisions' manifest if there is none; refuse one that differs.

    Raises:
        ValueError: if the saved manifest differs, naming what changed.
    """
    saved = read_damage_manifest(root)
    if not saved:
        write_damage_manifest(root, manifest)
        return
    changed = sorted(
        key for key in manifest.keys() | saved.keys() if manifest.get(key) != saved.get(key)
    )
    if changed:
        raise ValueError(
            f"the saved damage decisions were made with another {', '.join(changed)}; "
            f"move {root} aside to score again"
        )


def build_scores(
    catalog: CatalogConfig, decisions: pl.DataFrame, settings: DamageSettings
) -> tuple[DamageCheck, pl.DataFrame, dict[str, Any]]:
    """The cut's check on L, every usage's probability and flag, and the metrics.

    ``decisions`` holds every drawn usage's probability, and whether a word download alone holds
    the usage (``is_download``). The metrics' counts are the regular samples'; the downloads'
    usages are counted under ``downloads``, when there are any.

    Raises:
        ValueError: if one of L's usages has no probability.
    """
    labelled = load_labelled_usages(catalog).join(
        decisions.drop(_IS_DOWNLOAD), on=USAGE_KEY, how="left"
    )
    if labelled["probability"].null_count():
        raise ValueError(f"{labelled['probability'].null_count()} of L's usages have no score")
    check = compute_damage_check(
        labelled["probability"].to_numpy(),
        labelled["is_damaged"].to_numpy(),
        labelled["decade"].to_numpy(),
        share=settings.damaged_share,
    )
    # With no cut, no probability reaches it
    cut = check.cut if check.cut is not None else float("inf")
    is_heavy = pl.col("probability") >= cut
    scores = decisions.select(
        *USAGE_KEY,
        pl.col("probability").alias("damage_probability"),
        is_heavy.alias("ocr_heavy"),
    ).sort(USAGE_KEY)
    flagged_labelled = labelled.with_columns(is_heavy.alias("ocr_heavy"))
    with_decades = decisions.select(*USAGE_KEY, _IS_DOWNLOAD, is_heavy.alias("ocr_heavy")).join(
        load_decades(catalog), on="work_id", how="left"
    )
    regular = with_decades.filter(~pl.col(_IS_DOWNLOAD))
    downloads = with_decades.filter(_IS_DOWNLOAD)
    metrics: dict[str, Any] = {
        "model": settings.model,
        "damaged_share": settings.damaged_share,
        "usages": regular.height,
        "labelled": {
            "sentences": check.sentences,
            "damaged": check.damaged,
            "auc": round(check.auc, 4),
            "auc_inside_decades": round(check.auc_inside_groups, 4),
            "cut": check.cut,
            "flagged_share": round(check.flagged_share, 4),
            "found_share": round(check.found_share, 4),
            "damaged_share_of_flagged": None
            if check.damaged_share_of_flagged is None
            else round(check.damaged_share_of_flagged, 4),
            "flagged_share_by_decade": _share_by_decade(flagged_labelled),
        },
        "ocr_heavy": _report_heavy(regular),
    }
    if downloads.height:
        metrics["downloads"] = {"usages": downloads.height, "ocr_heavy": _report_heavy(downloads)}
    return check, scores, metrics


def load_labelled_usages(catalog: CatalogConfig) -> pl.DataFrame:
    """L's usages by their key (the word as the usages table names it), decade and damage mark."""
    lemmas = {word.reported_name: word.lemma for word in load_words(catalog)}
    rows = [
        (
            label.work_id,
            lemmas.get(label.word),
            label.content_key,
            label.decade,
            label.damaged == "yes",
        )
        for label in load_junk_labels(catalog).items.values()
        if label.set == "labelled"
    ]
    return pl.DataFrame(
        rows,
        schema={
            "work_id": pl.String(),
            "word": pl.String(),
            "content_key": pl.String(),
            "decade": pl.Int64(),
            "is_damaged": pl.Boolean(),
        },
        orient="row",
    )


def load_decades(catalog: CatalogConfig) -> pl.DataFrame:
    """Each kept work's decade, one row per work."""
    parts = [
        load_abstracts_part(catalog, part, ["work_id", "decade"])
        for part in abstracts_parts(catalog)
    ]
    return pl.concat(parts).unique("work_id", keep="first")


def _report_heavy(usages: pl.DataFrame) -> dict[str, Any]:
    """The usages' OCR-heavy count, its share, and the share in each decade."""
    heavy = int(usages["ocr_heavy"].sum())
    return {
        "usages": heavy,
        "share": round(heavy / max(usages.height, 1), 4),
        "share_by_decade": _share_by_decade(usages),
    }


def _share_by_decade(usages: pl.DataFrame) -> dict[str, float]:
    """The share of each decade's usages that are OCR-heavy."""
    shares = usages.group_by("decade").agg(pl.col("ocr_heavy").mean().alias("share")).sort("decade")
    return {str(decade): round(share, 4) for decade, share in shares.iter_rows()}
