"""The ``count-usage-pools`` command: every word's usage pool per field and year."""

from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console

from interpretant.catalog.config import CATALOG_FILE, CatalogConfig
from interpretant.cli.jobs import run_on_command_line
from interpretant.pipelines.count_usage_pools import count_usage_pools
from interpretant.pipelines.progress import Progress


@click.command("count-usage-pools")
@click.option(
    "--catalog",
    "catalog_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=CATALOG_FILE,
    show_default=True,
    help="The catalog file naming the inputs and outputs.",
)
def count_usage_pools_command(catalog_file: Path) -> None:
    """Count every word's usage pool per field and year, for the gap report.

    Drawn usages of kept regular abstracts, less the junk gate's exclusions and the damage
    detector's OCR-heavy usages, which are counted beside the pool (docs/preprocessing_phase.md,
    step 8).
    """
    run_on_command_line(
        "count-usage-pools",
        catalog_file,
        lambda catalog, progress, console: run_count_usage_pools(
            catalog, progress=progress, console=console
        ),
    )


def run_count_usage_pools(
    catalog: CatalogConfig, *, progress: Progress, console: Console
) -> dict[str, int]:
    """Count the usage pools; the rows, pooled and OCR-heavy usages, for the run log."""
    result = count_usage_pools(catalog, progress=progress)
    console.print(
        f"{result.pool:,} usages in the pools, {result.ocr_heavy:,} OCR-heavy beside them, "
        f"in {result.rows:,} rows"
    )
    return {"rows": result.rows, "pool": result.pool, "ocr_heavy": result.ocr_heavy}
