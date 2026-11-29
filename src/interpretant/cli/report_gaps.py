"""The ``report-gaps`` command: each comparison cell against the floor."""

from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console

from interpretant.catalog.config import CATALOG_FILE, CatalogConfig
from interpretant.cli.jobs import run_on_command_line
from interpretant.pipelines.params import CorpusSelection, ReportGapsSettings
from interpretant.pipelines.progress import Progress
from interpretant.pipelines.report_gaps import report_gaps


@click.command("report-gaps")
@click.option(
    "--catalog",
    "catalog_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=CATALOG_FILE,
    show_default=True,
    help="The catalog file naming the inputs and outputs.",
)
def report_gaps_command(catalog_file: Path) -> None:
    """Report each comparison cell's usable usages against the floor (decision agenda 4.8).

    Reads the comparisons, the usable usages and OpenAlex's word totals (params.yaml's
    report_gaps); writes data/processed/gap_report.md and .parquet and metrics/gap_report.json.
    """
    run_on_command_line(
        "report-gaps",
        catalog_file,
        lambda catalog, progress, console: run_report_gaps(
            catalog, progress=progress, console=console
        ),
    )


def run_report_gaps(
    catalog: CatalogConfig, *, progress: Progress, console: Console
) -> dict[str, int]:
    """Write the report; its comparisons, cells and cells under the floor, for the run log."""
    result = report_gaps(catalog, ReportGapsSettings(), CorpusSelection(), progress=progress)
    console.print(
        f"{result.cells_under_floor} of {result.cells} comparison cells are under the floor"
    )
    return {
        "comparisons": result.comparisons,
        "cells": result.cells,
        "cells_under_floor": result.cells_under_floor,
    }
