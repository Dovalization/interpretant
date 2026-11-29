"""The ``fetch-word-totals`` command: OpenAlex's totals for the comparison cells under the floor."""

from __future__ import annotations

import datetime
from pathlib import Path

import click
from rich.console import Console

from interpretant.catalog.comparisons import load_comparisons
from interpretant.catalog.config import CATALOG_FILE, CatalogConfig
from interpretant.catalog.gap_report_tables import load_usable_usages, save_word_totals
from interpretant.catalog.words import load_words
from interpretant.cli.jobs import run_on_command_line
from interpretant.corpus.openalex import OpenAlexClient, OpenAlexSettings
from interpretant.pipelines.fetch_word_totals import (
    fetch_word_totals,
    find_cells_under_floor,
)
from interpretant.pipelines.params import CorpusSelection, ReportGapsSettings
from interpretant.pipelines.progress import Progress
from interpretant.usages.usable_usages import sum_by_decade


@click.command("fetch-word-totals")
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
    default=150,
    show_default=True,
    help="The most cells to ask about (10 credits each); more under the floor stops the run.",
)
def fetch_word_totals_command(catalog_file: Path, max_requests: int) -> None:
    """Ask OpenAlex how many works hold each target in its comparison cells under the floor.

    One request per cell, with a word download's filters (decision agenda 4.8); needs the OpenAlex
    API key. Writes data/raw/word_totals/<date>.json, to be registered with dvc add.
    """
    run_on_command_line(
        "fetch-word-totals",
        catalog_file,
        lambda catalog, progress, console: run_fetch_word_totals(
            catalog, max_requests, progress=progress, console=console
        ),
    )


def run_fetch_word_totals(
    catalog: CatalogConfig, max_requests: int, *, progress: Progress, console: Console
) -> dict[str, int]:
    """Fetch the totals and write them; the cells asked, for the run log."""
    corpus = CorpusSelection()
    settings = ReportGapsSettings()
    comparisons = load_comparisons(
        catalog, load_words(catalog), fields=corpus.fields, decades=corpus.decades
    )
    usable = {
        (word, field, decade): count
        for word, field, decade, count, _ in sum_by_decade(load_usable_usages(catalog)).iter_rows()
    }
    cells = find_cells_under_floor(comparisons, usable, floor=settings.floor)
    progress.stage("asking OpenAlex", total=len(cells))
    client = OpenAlexClient(OpenAlexSettings().openalex_api_key)

    def count(filters: str) -> int:
        total = client.count(filters)
        progress.advance()
        return total

    fetched = datetime.datetime.now(tz=datetime.UTC).date().isoformat()
    totals = fetch_word_totals(cells, count, fetched=fetched, max_requests=max_requests)
    path = save_word_totals(catalog, fetched, totals)
    console.print(f"{len(totals)} cells under the floor of {settings.floor}; totals in {path}")
    return {"cells": len(totals)}
