"""Every word's usage pool per field and year (preprocessing step 8; decision agenda 4.8).

Part by part, the drawn usages of kept regular abstracts, less the junk gate's exclusions and the
damage detector's OCR-heavy usages, which are counted beside the pool (``usages.usage_pools``).
The gap report and the held-out comparisons' draft read the table.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from interpretant.catalog.abstracts import abstracts_parts, load_abstracts_part
from interpretant.catalog.config import CatalogConfig
from interpretant.catalog.gap_report_tables import USAGE_POOLS_COLUMNS, save_usage_pools
from interpretant.catalog.junk_gate_tables import load_junk_exclusions
from interpretant.catalog.parts import parse_part
from interpretant.catalog.usage_damage import USAGE_KEY, load_usage_damage_scores
from interpretant.catalog.usages import load_usages_part
from interpretant.pipelines.progress import SILENT, Progress
from interpretant.usages.usage_pools import count_part_usage_pools


@dataclass(frozen=True)
class UsagePoolsResult:
    """What the stage counted: the rows written, the usages in the pools and the OCR-heavy ones."""

    rows: int
    pool: int
    ocr_heavy: int


def count_usage_pools(catalog: CatalogConfig, *, progress: Progress = SILENT) -> UsagePoolsResult:
    """Count every part's usage pools and write the table.

    Raises:
        FileNotFoundError: if the abstracts table has no part, or the exclusions or the damage
            scores are missing.
        ValueError: if a usage outside the junk exclusions has no damage score.
    """
    parts = abstracts_parts(catalog)
    if not parts:
        raise FileNotFoundError(f"no part of the abstracts table under {catalog.abstracts.path}")
    exclusions = load_junk_exclusions(catalog)
    damage = load_usage_damage_scores(catalog).select(*USAGE_KEY, "ocr_heavy")
    progress.stage("counting usage pools", total=len(parts))
    counted = []
    for part in parts:
        field = parse_part(part).field
        counted.append(
            count_part_usage_pools(
                load_usages_part(catalog, part, [*USAGE_KEY, "drawn"]),
                load_abstracts_part(
                    catalog, part, ["work_id", "year", "decade", "source", "dropped_reason"]
                ),
                exclusions,
                damage,
                field=field,
            )
        )
        progress.advance()
    pools = pl.concat([pl.DataFrame(schema=USAGE_POOLS_COLUMNS), *counted]).sort(
        "word", "field", "year"
    )
    save_usage_pools(catalog, pools)
    return UsagePoolsResult(
        rows=pools.height,
        pool=int(pools["pool"].sum()),
        ocr_heavy=int(pools["ocr_heavy"].sum()),
    )
