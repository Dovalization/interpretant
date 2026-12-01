"""The ``audit-corpus`` command: the corpus audit and the verdict on Track B's sample."""

from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console

from interpretant.catalog.config import CATALOG_FILE, CatalogConfig
from interpretant.cli.jobs import run_on_command_line
from interpretant.pipelines.audit_corpus import audit_corpus
from interpretant.pipelines.params import AuditCorpusSettings, CorpusSelection
from interpretant.pipelines.progress import Progress


@click.command("audit-corpus")
@click.option(
    "--catalog",
    "catalog_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=CATALOG_FILE,
    show_default=True,
    help="The catalog file naming the inputs and outputs.",
)
def audit_corpus_command(catalog_file: Path) -> None:
    """Audit the corpus's journals, field labels and coverage, and size Track B (step I1).

    Reads the comparisons, the pooled usages, OpenAlex's stored records and the latest coverage
    counts (params.yaml's audit_corpus, fixed by docs/corpus_audit.md); writes
    data/processed/corpus_audit/, data/processed/corpus_audit.md and metrics/corpus_audit.json.
    """
    run_on_command_line(
        "audit-corpus",
        catalog_file,
        lambda catalog, progress, console: run_audit_corpus(
            catalog, progress=progress, console=console
        ),
    )


def run_audit_corpus(
    catalog: CatalogConfig, *, progress: Progress, console: Console
) -> dict[str, int]:
    """Write the audit and print its verdict; the comparisons keeping their sample, for the log."""
    result = audit_corpus(catalog, AuditCorpusSettings(), CorpusSelection(), progress=progress)
    console.print(
        f"{result.development_kept} of {result.development_comparisons} development comparisons "
        f"and {result.held_out_kept} of {result.held_out_measurable} measurable held-out changes "
        f"keep their sample: {result.verdict}"
    )
    return {
        "development_kept": result.development_kept,
        "held_out_kept": result.held_out_kept,
        "download_cells": result.download_cells,
    }
