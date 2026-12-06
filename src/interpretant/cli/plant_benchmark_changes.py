"""The ``plant-benchmark-changes`` command: sense changes planted in DWUG EN (step I3)."""

from __future__ import annotations

import os
from pathlib import Path

import click
from rich.console import Console

from interpretant.catalog.config import CATALOG_FILE, CatalogConfig
from interpretant.cli.jobs import run_on_command_line
from interpretant.pipelines.params import BenchmarkMeasuresSettings
from interpretant.pipelines.plant_benchmark_changes import plant_benchmark_changes
from interpretant.pipelines.progress import Progress

_TRIAL_TABLE = "planted_changes.parquet"
_TRIAL_METRICS = "planted_changes.json"


@click.command("plant-benchmark-changes")
@click.option(
    "--catalog",
    "catalog_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=CATALOG_FILE,
    show_default=True,
    help="The catalog file naming the inputs and outputs.",
)
@click.option(
    "--repeats",
    type=click.IntRange(min=1),
    default=None,
    help="A trial: this many draws per case and share instead of params.yaml's.",
)
@click.option(
    "--workers",
    type=click.IntRange(min=1),
    default=max(1, (os.cpu_count() or 1) - 2),
    show_default="the CPUs less two",
    help="Processes drawing the cases, each on one thread; the results do not depend on it.",
)
@click.option(
    "--trial-folder",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="A trial: write the table and summary here instead of the catalog's outputs.",
)
def plant_benchmark_changes_command(
    catalog_file: Path, repeats: int | None, workers: int, trial_folder: Path | None
) -> None:
    """Plant changes in sense shares from DWUG EN 3.0.0's clusters and score them (step I3).

    Rises and replacements of a sense's share and a spread-only case, each draw scored by every
    measure and its shuffle test (docs/benchmark_measures.md, part 2). The run stops, writing
    nothing, if J's false alarms with nothing planted fall outside 3% to 7%; the stopping rule is
    reported.
    """
    run_on_command_line(
        "plant-benchmark-changes",
        catalog_file,
        lambda catalog, progress, console: run_plant_benchmark_changes(
            catalog, repeats, trial_folder, workers=workers, progress=progress, console=console
        ),
    )


def run_plant_benchmark_changes(
    catalog: CatalogConfig,
    repeats: int | None,
    trial_folder: Path | None,
    *,
    workers: int,
    progress: Progress,
    console: Console,
) -> dict[str, int]:
    """Draw and score the planted changes; the cases and draws, for the run log."""
    settings = BenchmarkMeasuresSettings()
    if repeats is not None:
        settings = settings.model_copy(update={"repeats": repeats})
    table_path, metrics_path = catalog.planted_changes.path, catalog.planted_changes_metrics.path
    if trial_folder is not None:
        table_path, metrics_path = trial_folder / _TRIAL_TABLE, trial_folder / _TRIAL_METRICS
    result = plant_benchmark_changes(
        catalog,
        settings,
        table_path=table_path,
        metrics_path=metrics_path,
        workers=workers,
        progress=progress,
    )
    console.print(
        f"{result.cases} planted cases, {result.draws:,} draws; J's false alarms with nothing "
        f"planted {result.false_alarm_rate:.3f}; summary in {metrics_path}"
    )
    return {"cases": result.cases, "draws": result.draws}
