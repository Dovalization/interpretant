"""The ``build-junk-gate`` command: the records' calls, the OCR scores and the cell screen."""

from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console

from interpretant.catalog.config import CATALOG_FILE, CatalogConfig
from interpretant.cli.jobs import run_on_command_line
from interpretant.cli.options import default_process_count, process_count_option
from interpretant.pipelines.build_junk_gate import (
    JunkGateResult,
    OcrSettings,
    ScreenSettings,
    build_junk_gate,
)
from interpretant.pipelines.params import DecisionSettings
from interpretant.pipelines.progress import Progress


@click.command("build-junk-gate")
@click.option(
    "--catalog",
    "catalog_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=CATALOG_FILE,
    show_default=True,
    help="The catalog file naming the inputs and outputs.",
)
@process_count_option
def build_junk_gate_command(catalog_file: Path, process_count: int | None) -> None:
    """Call every record behind a drawn usage junk or not and screen the cells (docs/junk_gate.md).

    A record is junk when both decision models call it junk (params.yaml's junk_gate.decision,
    their scores from score-records), each model's cut-offs set on L in folds by source; L's
    records are called by their own fold's. Each drawn usage gets its sentence's OCR score
    (junk_gate.ocr), and the screen (junk_gate.screen) flags the cells with an excess of usages
    from records called junk. Writes the records' calls, the usages' OCR scores, the cells and
    metrics/junk_gate.json (words by their reported names). All of that reads the regular samples
    alone; the word downloads' records and cells, screened against the regular samples' decade
    rates, are written beside them. Each worker process takes whole parts.
    Progress is shown live: a bar in a terminal, a line every half minute in a log file.
    """
    run_on_command_line(
        "build-junk-gate",
        catalog_file,
        lambda catalog, progress, console: run_build_junk_gate(
            catalog, process_count, progress=progress, console=console
        ),
    )


def run_build_junk_gate(
    catalog: CatalogConfig, process_count: int | None, *, progress: Progress, console: Console
) -> dict[str, int]:
    """Write the gate's scores, cells and metrics; their counts for the run log."""
    result = build_junk_gate(
        catalog,
        DecisionSettings(),
        ScreenSettings(),
        OcrSettings(),
        process_count=process_count or default_process_count(),
        progress=progress,
    )
    console.print(format_junk_gate_result(result))
    return {
        "records": result.record_count,
        "usages": result.usage_count,
        "labelled_records": result.labelled_count,
        "meets_bar": int(result.quality.meets_bar),
        "gated_cells": result.gated_count,
        "flagged_cells": result.flagged_count,
        "download_records": result.download_record_count,
        "download_gated_cells": result.download_gated_count,
        "download_flagged_cells": result.download_flagged_count,
    }


def format_junk_gate_result(result: JunkGateResult) -> str:
    """The result in three lines: the call against its bar, the screen, then the downloads."""
    sensitivity, specificity = result.quality.sensitivity, result.quality.specificity
    verdict = "meets" if result.quality.meets_bar else "fails"
    return (
        f"{result.record_count:,} records called and {result.usage_count:,} drawn usages scored; "
        f"on {result.labelled_count:,} records of L, by their folds' cut-offs: sensitivity "
        f"{sensitivity.share:.3f} ({sensitivity.count} of {sensitivity.total}), specificity "
        f"{specificity.share:.3f} ({specificity.count} of {specificity.total}), {verdict} the bar\n"
        f"{result.flagged_count} of {result.gated_count} gated cells flagged by the screen\n"
        f"downloads: {result.download_record_count:,} records called, "
        f"{result.download_flagged_count} of {result.download_gated_count} gated cells flagged"
    )
