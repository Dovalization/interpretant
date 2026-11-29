"""The ``count-usable-usages`` command: every word's usable usages per field and year."""

from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console

from interpretant.catalog.config import CATALOG_FILE, CatalogConfig
from interpretant.cli.jobs import run_on_command_line
from interpretant.pipelines.count_usable_usages import count_usable_usages
from interpretant.pipelines.progress import Progress


@click.command("count-usable-usages")
@click.option(
    "--catalog",
    "catalog_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=CATALOG_FILE,
    show_default=True,
    help="The catalog file naming the inputs and outputs.",
)
def count_usable_usages_command(catalog_file: Path) -> None:
    """Count every word's usable usages per field and year, for the gap report.

    Drawn usages of kept regular abstracts, less the junk gate's exclusions, with the damage
    detector's OCR-heavy usages counted beside them (docs/preprocessing_phase.md, step 8).
    """
    run_on_command_line(
        "count-usable-usages",
        catalog_file,
        lambda catalog, progress, console: run_count_usable_usages(
            catalog, progress=progress, console=console
        ),
    )


def run_count_usable_usages(
    catalog: CatalogConfig, *, progress: Progress, console: Console
) -> dict[str, int]:
    """Count the usable usages; the rows, usable and OCR-heavy usages, for the run log."""
    result = count_usable_usages(catalog, progress=progress)
    console.print(
        f"{result.usable:,} usable usages ({result.ocr_heavy:,} OCR-heavy) in {result.rows:,} rows"
    )
    return {"rows": result.rows, "usable": result.usable, "ocr_heavy": result.ocr_heavy}
