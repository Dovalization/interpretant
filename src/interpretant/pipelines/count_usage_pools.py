"""Every word's usage pool per field and year (preprocessing step 8; decision agenda 4.8).

Part by part, the drawn usages of kept abstracts, less the junk gate's exclusions and the damage
detector's OCR-heavy usages, which are counted beside the pool (``usages.usage_pools``). A work
counts in every field it was sampled for, and once in the rows over all fields. A word with a
download part is counted in its download alone, every other word in the regular samples (one source
per word, agenda 4.8). The gap report and the held-out comparisons' draft read the table.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from interpretant.catalog.abstracts import abstracts_parts, load_abstracts_part
from interpretant.catalog.config import CatalogConfig
from interpretant.catalog.gap_report_tables import save_usage_pools
from interpretant.catalog.junk_gate_tables import (
    list_junk_exclusions_topups,
    load_junk_exclusions,
)
from interpretant.catalog.parts import ALL_FIELDS, parse_part
from interpretant.catalog.usage_damage import USAGE_KEY, load_usage_damage_scores
from interpretant.catalog.usages import load_usages_part
from interpretant.catalog.words import load_words
from interpretant.pipelines.progress import SILENT, Progress
from interpretant.usages.usage_pools import count_part_usage_pools, sum_parts


@dataclass(frozen=True)
class UsagePoolsResult:
    """What the stage counted: the rows written, and the pooled and OCR-heavy usages, each once."""

    rows: int
    pool: int
    ocr_heavy: int


def count_usage_pools(catalog: CatalogConfig, *, progress: Progress = SILENT) -> UsagePoolsResult:
    """Count every part's usage pools and write the table.

    Raises:
        FileNotFoundError: if the abstracts table has no part, the exclusions or the damage
            scores are missing, or a word is downloaded and no top-up's exclusions are written.
        ValueError: if a download part's token is no word's, or a usage outside the junk
            exclusions has no damage score.
    """
    parts = abstracts_parts(catalog)
    if not parts:
        raise FileNotFoundError(f"no part of the abstracts table under {catalog.abstracts.path}")
    download_sources = find_download_sources(catalog, parts)
    if download_sources and not list_junk_exclusions_topups(catalog):
        raise FileNotFoundError(
            "words are downloaded and the junk gate's top-up has written no exclusions: score "
            "the top-up first (docs/junk_gate.md)"
        )
    exclusions = load_junk_exclusions(catalog)
    damage = load_usage_damage_scores(catalog).select(*USAGE_KEY, "ocr_heavy")
    progress.stage("counting usage pools", total=len(parts))
    counted = []
    for part in parts:
        counted.append(
            count_part_usage_pools(
                load_usages_part(catalog, part, [*USAGE_KEY, "drawn"]),
                load_abstracts_part(
                    catalog,
                    part,
                    ["work_id", "year", "decade", "fields", "source", "dropped_reason"],
                ),
                exclusions,
                damage,
                part=part,
                download_sources=download_sources,
            )
        )
        progress.advance()
    pools = sum_parts(counted)
    save_usage_pools(catalog, pools)
    # The rows over all fields count each usage once
    once = pools.filter(pl.col("field") == ALL_FIELDS)
    return UsagePoolsResult(
        rows=pools.height, pool=int(once["pool"].sum()), ocr_heavy=int(once["ocr_heavy"].sum())
    )


def find_download_sources(catalog: CatalogConfig, parts: list[str]) -> dict[str, str]:
    """Each downloaded word's lemma and its download's source, from the download parts' tokens.

    Raises:
        ValueError: if a download part's token is no word's.
    """
    downloads = {parse_part(part) for part in parts if parse_part(part).is_download}
    lemmas = {word.download_token: word.lemma for word in load_words(catalog)}
    unknown = sorted({part.token for part in downloads} - set(lemmas))
    if unknown:
        raise ValueError(f"download parts of no word in the word table: {unknown}")
    return {lemmas[part.token]: part.source for part in downloads}
