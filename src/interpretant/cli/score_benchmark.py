"""The ``score-benchmark`` command: the measures against DWUG EN's graded change (step I3)."""

from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console

from interpretant.catalog.config import CATALOG_FILE, CatalogConfig
from interpretant.cli.jobs import run_on_command_line
from interpretant.pipelines.params import BenchmarkMeasuresSettings
from interpretant.pipelines.progress import Progress
from interpretant.pipelines.score_benchmark import score_benchmark

_TRIAL_TABLE = "benchmark_measures.parquet"
_TRIAL_METRICS = "benchmark_measures.json"


@click.command("score-benchmark")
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
    type=click.IntRange(min=2),
    default=None,
    help="A trial: this many shuffled periods and small samples instead of params.yaml's.",
)
@click.option(
    "--trial-folder",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="A trial: write the table and summary here instead of the catalog's outputs.",
)
def score_benchmark_command(
    catalog_file: Path, repeats: int | None, trial_folder: Path | None
) -> None:
    """Score each measure against DWUG EN 3.0.0's graded change (step I3, part 1).

    J, APD, PRT, spread and Track B's candidates, each with a BCa interval over words, shuffled
    periods and small samples, beside a frequency baseline (docs/benchmark_measures.md). The run
    stops first if J, APD and PRT miss round U's agreement on 2.0.1.
    """
    run_on_command_line(
        "score-benchmark",
        catalog_file,
        lambda catalog, progress, console: run_score_benchmark(
            catalog, repeats, trial_folder, progress=progress, console=console
        ),
    )


def run_score_benchmark(
    catalog: CatalogConfig,
    repeats: int | None,
    trial_folder: Path | None,
    *,
    progress: Progress,
    console: Console,
) -> dict[str, int]:
    """Score the benchmark; the words scored, for the run log."""
    settings = BenchmarkMeasuresSettings()
    if repeats is not None:
        settings = settings.model_copy(update={"repeats": repeats})
    table_path, metrics_path = (
        catalog.benchmark_measures.path,
        catalog.benchmark_measures_metrics.path,
    )
    if trial_folder is not None:
        table_path, metrics_path = trial_folder / _TRIAL_TABLE, trial_folder / _TRIAL_METRICS
    result = score_benchmark(
        catalog, settings, table_path=table_path, metrics_path=metrics_path, progress=progress
    )
    console.print(
        f"{result.words} DWUG EN words scored; round U's check passed "
        f"(J {result.round_u['j']:.3f}, APD {result.round_u['apd']:.3f}, "
        f"PRT {result.round_u['prt']:.3f}); summary in {metrics_path}"
    )
    return {"words": result.words}
