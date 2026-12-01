"""The corpus audit (inference step I1; docs/corpus_audit.md).

Reads the comparisons (development and held-out), every part's kept abstracts and pooled usages
(as ``count_usage_pools`` pools them), the junk exclusions, the damage flags, each word's source,
OpenAlex's stored record of every work and the latest coverage counts, and writes the audit's
measures (``review.corpus_audit``) as a folder of tables, a page, and its counts and the verdict on
Track B's sample in git. Metadata and counts only: no vector, no distance, no text.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from interpretant.catalog.abstracts import abstracts_parts, load_abstracts_part
from interpretant.catalog.comparisons import load_comparisons
from interpretant.catalog.config import CatalogConfig
from interpretant.catalog.corpus_audit_tables import load_coverage_counts, save_corpus_audit
from interpretant.catalog.junk_gate_tables import (
    list_junk_exclusions_topups,
    load_junk_exclusions,
)
from interpretant.catalog.metadata import load_work_metadata_table
from interpretant.catalog.parts import DOWNLOAD_SOURCE_PREFIX, REGULAR_SOURCE
from interpretant.catalog.usage_damage import USAGE_KEY, load_usage_damage_scores
from interpretant.catalog.usages import load_usages_part
from interpretant.catalog.words import load_words
from interpretant.corpus.work_metadata import AUDIT_METADATA_SCHEMA, build_audit_works
from interpretant.pipelines.count_usage_pools import find_download_sources
from interpretant.pipelines.params import AuditCorpusSettings, CorpusSelection
from interpretant.pipelines.progress import SILENT, Progress
from interpretant.review.corpus_audit import (
    AuditThresholds,
    build_audit_usages,
    build_comparison_tables,
    build_download_audit,
    compute_home_fields,
    compute_journal_cells,
    render_audit_page,
    summarize_audit,
)
from interpretant.usages.usage_pools import find_part_pool_usages

_ABSTRACT_COLUMNS = ["work_id", "year", "decade", "fields", "source", "dropped_reason"]


@dataclass(frozen=True)
class CorpusAuditResult:
    """What the audit found: the verdict, and the comparisons keeping their sample by kind."""

    verdict: str
    development_kept: int
    development_comparisons: int
    held_out_kept: int
    held_out_measurable: int
    download_cells: int


def audit_corpus(
    catalog: CatalogConfig,
    settings: AuditCorpusSettings,
    corpus: CorpusSelection,
    *,
    progress: Progress = SILENT,
) -> CorpusAuditResult:
    """Measure the corpus and write the audit.

    Raises:
        FileNotFoundError: if the held-out comparisons, a word table, the exclusions or the damage
            scores are missing, the abstracts table has no part, or a word is downloaded and no
            top-up's exclusions are written.
        ValueError: if a comparison breaks a rule of the table, a download part's token is no
            word's, or a usage outside the junk exclusions has no damage score.
    """
    comparisons = load_comparisons(
        catalog, load_words(catalog), fields=corpus.fields, decades=corpus.decades
    )
    parts = abstracts_parts(catalog)
    if not parts:
        raise FileNotFoundError(f"no part of the abstracts table under {catalog.abstracts.path}")
    download_sources = find_download_sources(catalog, parts)
    if download_sources and not list_junk_exclusions_topups(catalog):
        raise FileNotFoundError(
            "words are downloaded and the junk gate's top-up has written no exclusions: score "
            "the top-up first (docs/junk_gate.md)"
        )
    pool_usages, kept = _read_parts(
        catalog, parts, download_sources=download_sources, progress=progress
    )
    progress.stage("reading the works' metadata")
    works = build_audit_works(load_work_metadata_table(catalog, AUDIT_METADATA_SCHEMA))
    coverage = load_coverage_counts(catalog)
    progress.stage("measuring")
    thresholds = AuditThresholds(**settings.model_dump())
    regular_works = kept.filter(pl.col("source") == REGULAR_SOURCE).select(
        "work_id", "year", "decade", "fields"
    )
    # A download's work counts in every field it was downloaded for, as a regular work does
    download_works = (
        kept.filter(pl.col("source") != REGULAR_SOURCE)
        .explode("fields")
        .select(
            pl.col("source").str.strip_prefix(DOWNLOAD_SOURCE_PREFIX).alias("token"),
            pl.col("fields").alias("field"),
            "decade",
            "work_id",
            "year",
        )
    )
    home_fields = compute_home_fields(regular_works, works, home_share=settings.home_share)
    periods, compared = build_comparison_tables(
        comparisons,
        build_audit_usages(pool_usages, works, home_fields),
        compute_journal_cells(regular_works, works),
        coverage,
        fields=corpus.fields,
        thresholds=thresholds,
    )
    downloads = build_download_audit(download_works, regular_works, works, home_fields)
    summary = summarize_audit(compared, downloads.downloads, thresholds=thresholds)
    tables = {
        "periods": periods,
        "comparisons": compared,
        "downloads": downloads.downloads,
        "download_years": downloads.years,
        "download_types": downloads.types,
        "coverage": coverage,
    }
    page = render_audit_page(periods, compared, downloads.downloads, coverage, summary)
    save_corpus_audit(catalog, tables, page, summary)
    return CorpusAuditResult(
        verdict=summary["verdict"],
        development_kept=summary["development"]["kept"],
        development_comparisons=summary["development"]["comparisons"],
        held_out_kept=summary["held_out_change"]["kept"],
        held_out_measurable=summary["held_out_change"]["measurable"],
        download_cells=downloads.downloads.height,
    )


def _read_parts(
    catalog: CatalogConfig,
    parts: list[str],
    *,
    download_sources: dict[str, str],
    progress: Progress,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Every part's pooled usages, and its kept works."""
    exclusions = load_junk_exclusions(catalog)
    damage = load_usage_damage_scores(catalog).select(*USAGE_KEY, "ocr_heavy")
    progress.stage("reading the parts", total=len(parts))
    pool_usages, kept_works = [], []
    for part in parts:
        abstracts = load_abstracts_part(catalog, part, _ABSTRACT_COLUMNS)
        pool_usages.append(
            find_part_pool_usages(
                load_usages_part(catalog, part, [*USAGE_KEY, "drawn"]),
                abstracts,
                exclusions,
                damage,
                part=part,
                download_sources=download_sources,
            )
        )
        kept_works.append(
            abstracts.filter(pl.col("dropped_reason").is_null()).drop("dropped_reason")
        )
        progress.advance()
    return pl.concat(pool_usages), pl.concat(kept_works)
