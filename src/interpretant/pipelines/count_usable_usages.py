"""Every word's usable usages per field and year (preprocessing step 8; decision agenda 4.8).

Part by part, the drawn usages of kept regular abstracts, less the junk gate's exclusions, with the
damage detector's OCR-heavy usages counted beside them (``usages.usable_usages``). The gap report
and the held-out comparisons' draft read the table.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from interpretant.catalog.abstracts import abstracts_parts, load_abstracts_part
from interpretant.catalog.config import CatalogConfig
from interpretant.catalog.gap_report_tables import USABLE_USAGES_COLUMNS, save_usable_usages
from interpretant.catalog.junk_gate_tables import load_junk_exclusions
from interpretant.catalog.parts import parse_part
from interpretant.catalog.usage_damage import USAGE_KEY, load_usage_damage_scores
from interpretant.catalog.usages import load_usages_part
from interpretant.pipelines.progress import SILENT, Progress
from interpretant.usages.usable_usages import count_part_usable_usages


@dataclass(frozen=True)
class UsableUsagesResult:
    """What the stage counted: the rows written and the usable and OCR-heavy usages."""

    rows: int
    usable: int
    ocr_heavy: int


def count_usable_usages(
    catalog: CatalogConfig, *, progress: Progress = SILENT
) -> UsableUsagesResult:
    """Count every part's usable usages and write the table.

    Raises:
        FileNotFoundError: if the abstracts table has no part, or the exclusions or the damage
            scores are missing.
        ValueError: if a usable usage has no damage score.
    """
    parts = abstracts_parts(catalog)
    if not parts:
        raise FileNotFoundError(f"no part of the abstracts table under {catalog.abstracts.path}")
    exclusions = load_junk_exclusions(catalog)
    damage = load_usage_damage_scores(catalog).select(*USAGE_KEY, "ocr_heavy")
    progress.stage("counting usable usages", total=len(parts))
    counted = []
    for part in parts:
        field = parse_part(part).field
        counted.append(
            count_part_usable_usages(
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
    usable = pl.concat([pl.DataFrame(schema=USABLE_USAGES_COLUMNS), *counted]).sort(
        "word", "field", "year"
    )
    save_usable_usages(catalog, usable)
    return UsableUsagesResult(
        rows=usable.height,
        usable=int(usable["usable"].sum()),
        ocr_heavy=int(usable["ocr_heavy"].sum()),
    )
