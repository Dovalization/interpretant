"""The development comparisons' samples (inference step I2; `docs/inference_phase.md`).

For each development comparison and each of its two periods, every drawn usage of its target in
kept abstracts of the word's one source (its download, or the regular samples) in the period's
cells (``usages.usage_pools.find_part_sample_usages``), with the junk gate's exclusions kept and
flagged; then two samples of n usages by the seeded draw key, ``main`` and ``with_all``
(``usages.samples``). Held-out comparisons are never sampled here: they are dropped as soon as the
comparisons are read, and no held-out word's usages, download or damage scores are kept past the
read that loads them.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass

import polars as pl

from interpretant.catalog.abstracts import abstracts_parts, load_abstracts_part
from interpretant.catalog.comparisons import Comparison, load_comparisons
from interpretant.catalog.config import CatalogConfig
from interpretant.catalog.junk_gate_tables import (
    list_junk_exclusions_topups,
    load_junk_exclusions,
)
from interpretant.catalog.parts import parse_part, sort_regular_first
from interpretant.catalog.samples import SAMPLES_COLUMNS, save_samples
from interpretant.catalog.usage_damage import USAGE_KEY, load_usage_damage_scores
from interpretant.catalog.usages import load_usages_part
from interpretant.catalog.words import load_words
from interpretant.pipelines.count_usage_pools import find_download_sources
from interpretant.pipelines.params import CorpusSelection, DetectChangeSettings
from interpretant.pipelines.progress import SILENT, Progress
from interpretant.usages.samples import (
    VARIANTS,
    draw_sample,
    find_period_usages,
    select_variant_pool,
)
from interpretant.usages.usage_pools import (
    SAMPLE_SPAN_COLUMNS,
    SAMPLE_TRAIT_COLUMNS,
    find_part_sample_usages,
)

_ABSTRACT_COLUMNS = ["work_id", "year", "decade", "fields", "source", "dropped_reason"]
_USAGE_COLUMNS = [*USAGE_KEY, "drawn", *SAMPLE_SPAN_COLUMNS, *SAMPLE_TRAIT_COLUMNS]


@dataclass(frozen=True)
class DrawSamplesResult:
    """What the stage drew: its comparisons, the rows written and the main samples short of n."""

    comparisons: int
    rows: int
    periods_short: int


def draw_samples(
    catalog: CatalogConfig,
    settings: DetectChangeSettings,
    corpus: CorpusSelection,
    *,
    progress: Progress = SILENT,
) -> DrawSamplesResult:
    """Draw every development comparison period's two samples and write them with their counts.

    Raises:
        FileNotFoundError: if the abstracts table has no part, the held-out comparisons, a word
            table, the exclusions or the damage scores are missing, or a word is downloaded and no
            top-up's exclusions are written.
        ValueError: if a comparison breaks a rule of the table, a download part's token is no
            word's, or a usage outside the junk exclusions has no damage score.
    """
    comparisons = load_development_comparisons(catalog, corpus)
    usages = find_sample_usages(
        catalog, {comparison.target for comparison in comparisons}, progress=progress
    )
    progress.stage("drawing the samples", total=len(comparisons))
    samples: list[pl.DataFrame] = []
    metrics: dict[str, dict[str, dict[str, dict[str, int]]]] = {}
    for comparison in comparisons:
        drawn, metrics[comparison.comparison] = draw_comparison_samples(
            usages, comparison, seed=settings.sample_seed
        )
        samples.append(drawn)
        progress.advance()
    table = pl.concat([pl.DataFrame(schema=SAMPLES_COLUMNS), *samples])
    save_samples(catalog, table, {"sample_seed": settings.sample_seed, "comparisons": metrics})
    periods_short = sum(
        1
        for comparison in comparisons
        for counts in metrics[comparison.comparison].values()
        if counts["main"]["drawn"] < comparison.n
    )
    return DrawSamplesResult(
        comparisons=len(comparisons), rows=table.height, periods_short=periods_short
    )


def draw_comparison_samples(
    usages: pl.DataFrame, comparison: Comparison, *, seed: int
) -> tuple[pl.DataFrame, dict[str, dict[str, dict[str, int]]]]:
    """One comparison's samples (``SAMPLES_COLUMNS``), and per period and variant its counts.

    ``usages`` are ``find_sample_usages``'s; the counts are the pool drawn from and the usages
    drawn.
    """
    samples: list[pl.DataFrame] = []
    counts: dict[str, dict[str, dict[str, int]]] = {}
    for period_name, period in comparison.periods:
        period_usages = find_period_usages(
            usages, word=comparison.target, field=comparison.field, decades=period.decades
        )
        counts[period_name] = {}
        for variant in VARIANTS:
            pool = select_variant_pool(period_usages, variant)
            sample = draw_sample(pool, n=comparison.n, seed=seed)
            samples.append(
                sample.with_columns(
                    pl.lit(comparison.comparison).alias("comparison"),
                    pl.lit(period_name).alias("period"),
                    pl.lit(variant).alias("variant"),
                ).select(SAMPLES_COLUMNS.names())
            )
            counts[period_name][variant] = {"pool": pool.height, "drawn": sample.height}
    return pl.concat(samples), counts


def load_development_comparisons(
    catalog: CatalogConfig, corpus: CorpusSelection
) -> list[Comparison]:
    """The development comparisons, read and checked with the held-out ones, which are dropped.

    Raises:
        FileNotFoundError: if the held-out comparisons or a word table is missing.
        ValueError: if a comparison breaks a rule of the table.
    """
    comparisons = load_comparisons(
        catalog, load_words(catalog), fields=corpus.fields, decades=corpus.decades
    )
    return [comparison for comparison in comparisons if not comparison.is_held_out]


def find_sample_usages(
    catalog: CatalogConfig, targets: Collection[str], *, progress: Progress = SILENT
) -> pl.DataFrame:
    """Every part's usages of the targets that a sample may draw, regular parts first.

    A download part of a word that is not a target is never read; every other part's usages,
    exclusions and damage scores are cut to the targets' as they are loaded.

    Raises:
        FileNotFoundError: if the abstracts table has no part, the exclusions or the damage
            scores are missing, or a word is downloaded and no top-up's exclusions are written.
        ValueError: if a download part's token is no word's, or a usage outside the junk
            exclusions has no damage score.
    """
    parts = sort_regular_first(abstracts_parts(catalog))
    if not parts:
        raise FileNotFoundError(f"no part of the abstracts table under {catalog.abstracts.path}")
    download_sources = find_download_sources(catalog, parts)
    if download_sources and not list_junk_exclusions_topups(catalog):
        raise FileNotFoundError(
            "words are downloaded and the junk gate's top-up has written no exclusions: score "
            "the top-up first (docs/junk_gate.md)"
        )
    target_sources = {word: source for word, source in download_sources.items() if word in targets}
    is_target = pl.col("word").is_in(list(targets))
    exclusions = load_junk_exclusions(catalog).filter(is_target)
    damage = load_usage_damage_scores(catalog).filter(is_target).select(*USAGE_KEY, "ocr_heavy")
    read = _parts_to_read(parts, target_sources.values())
    if not read:
        raise FileNotFoundError("the abstracts table holds no part a target's usages come from")
    progress.stage("reading the targets' usages", total=len(read))
    found = []
    for part in read:
        found.append(
            find_part_sample_usages(
                load_usages_part(catalog, part, _USAGE_COLUMNS).filter(is_target),
                load_abstracts_part(catalog, part, _ABSTRACT_COLUMNS),
                exclusions,
                damage,
                part=part,
                download_sources=target_sources,
            )
        )
        progress.advance()
    return pl.concat(found)


def _parts_to_read(parts: Sequence[str], target_sources: Collection[str]) -> list[str]:
    """The regular parts, and the download parts that are a target's source."""
    return [
        part
        for part in parts
        if not parse_part(part).is_download or parse_part(part).source in target_sources
    ]
