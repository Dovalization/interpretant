"""The ``draw-samples`` command: the development comparisons' samples."""

from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console

from interpretant.catalog.config import CATALOG_FILE, CatalogConfig
from interpretant.cli.jobs import run_on_command_line
from interpretant.pipelines.draw_samples import draw_samples
from interpretant.pipelines.params import CorpusSelection, DetectChangeSettings
from interpretant.pipelines.progress import Progress


@click.command("draw-samples")
@click.option(
    "--catalog",
    "catalog_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=CATALOG_FILE,
    show_default=True,
    help="The catalog file naming the inputs and outputs.",
)
def draw_samples_command(catalog_file: Path) -> None:
    """Draw each development comparison period's samples of n usages (inference step I2).

    Two samples per period by the seeded draw key (params.yaml's detect_change): without the junk
    exclusions and the OCR-heavy usages, and from every usage. Held-out comparisons are never
    sampled. Writes data/processed/samples.parquet and metrics/samples.json.
    """
    run_on_command_line(
        "draw-samples",
        catalog_file,
        lambda catalog, progress, console: run_draw_samples(
            catalog, progress=progress, console=console
        ),
    )


def run_draw_samples(
    catalog: CatalogConfig, *, progress: Progress, console: Console
) -> dict[str, int]:
    """Draw the samples; the comparisons, rows and main samples short of n, for the run log."""
    result = draw_samples(catalog, DetectChangeSettings(), CorpusSelection(), progress=progress)
    console.print(
        f"{result.rows:,} usages drawn for {result.comparisons} comparisons; "
        f"{result.periods_short} main samples short of n"
    )
    return {
        "comparisons": result.comparisons,
        "rows": result.rows,
        "periods_short": result.periods_short,
    }
