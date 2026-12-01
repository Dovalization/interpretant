"""The ``fetch-coverage-counts`` command: OpenAlex's counts of works per field and decade."""

from __future__ import annotations

import datetime
from collections.abc import Sequence
from pathlib import Path

import click
from rich.console import Console

from interpretant.catalog.config import CATALOG_FILE, CatalogConfig
from interpretant.catalog.corpus_audit_tables import save_coverage_counts
from interpretant.cli.jobs import run_on_command_line
from interpretant.corpus.openalex import OpenAlexClient, OpenAlexSettings
from interpretant.pipelines.fetch_coverage_counts import (
    count_coverage_requests,
    fetch_coverage_counts,
)
from interpretant.pipelines.params import CorpusSelection
from interpretant.pipelines.progress import Progress


@click.command("fetch-coverage-counts")
@click.option(
    "--catalog",
    "catalog_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=CATALOG_FILE,
    show_default=True,
    help="The catalog file naming the inputs and outputs.",
)
@click.option(
    "--max-requests",
    type=click.IntRange(min=1),
    default=600,
    show_default=True,
    help="The most counting requests to send; a fetch needing more stops before the first.",
)
def fetch_coverage_counts_command(catalog_file: Path, max_requests: int) -> None:
    """Ask OpenAlex how many works each field and decade holds, with and without an abstract.

    Under the corpus's own filters (params.yaml's corpus): works in all and with an abstract, each
    by publisher (the ten largest) and by open access, six requests per cell
    (docs/corpus_audit.md, item 3); needs the OpenAlex API key. Writes
    data/raw/coverage_counts/<date>.json, to be registered with dvc add.
    """
    run_on_command_line(
        "fetch-coverage-counts",
        catalog_file,
        lambda catalog, progress, console: run_fetch_coverage_counts(
            catalog, max_requests, progress=progress, console=console
        ),
    )


def run_fetch_coverage_counts(
    catalog: CatalogConfig, max_requests: int, *, progress: Progress, console: Console
) -> dict[str, int]:
    """Fetch the counts and write them; the cells and the counts, for the run log."""
    corpus = CorpusSelection()
    progress.stage("asking OpenAlex", total=count_coverage_requests(corpus.fields, corpus.decades))
    client = OpenAlexClient(OpenAlexSettings().openalex_api_key)

    def count(filters: str) -> int:
        total = client.count(filters)
        progress.advance()
        return total

    def count_groups(filters: str, group_by: str) -> Sequence[tuple[str, int]]:
        groups = client.group_counts(filters, group_by)
        progress.advance()
        return groups

    fetched = datetime.datetime.now(tz=datetime.UTC).date().isoformat()
    counts = fetch_coverage_counts(
        corpus.fields,
        corpus.decades,
        count,
        count_groups,
        fetched=fetched,
        max_requests=max_requests,
    )
    path = save_coverage_counts(catalog, fetched, counts)
    cells = len(corpus.fields) * len(corpus.decades)
    console.print(f"{len(counts):,} counts for {cells} cells in {path}")
    return {"cells": cells, "counts": len(counts)}
