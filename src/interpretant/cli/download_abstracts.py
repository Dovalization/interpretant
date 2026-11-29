"""The ``download-abstracts`` command: an approved download plan, carried out."""

from __future__ import annotations

import datetime
from pathlib import Path

import click
from rich.console import Console

from interpretant.catalog.config import CATALOG_FILE, CatalogConfig
from interpretant.catalog.download_plans import check_download_plans, read_download_plan
from interpretant.catalog.downloads import DownloadRoots, default_roots
from interpretant.catalog.words import load_words
from interpretant.cli.jobs import run_on_command_line
from interpretant.corpus.openalex import OpenAlexClient, OpenAlexSettings
from interpretant.pipelines.download_abstracts import download_plan
from interpretant.pipelines.params import CorpusSelection
from interpretant.pipelines.progress import Progress


@click.command("download-abstracts")
@click.option(
    "--catalog",
    "catalog_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=CATALOG_FILE,
    show_default=True,
    help="The catalog file naming the inputs and outputs.",
)
@click.option(
    "--plan",
    "plan_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    required=True,
    help="The approved plan, under curated/download_plans/ or curated/held_out_download_plans/.",
)
@click.option(
    "--limit",
    type=click.IntRange(min=1),
    default=None,
    help="A trial: ask for at most this many works per period.",
)
@click.option(
    "--out",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="A trial's folder in place of the catalog's download trees.",
)
def download_abstracts_command(
    catalog_file: Path, plan_file: Path, limit: int | None, out: Path | None
) -> None:
    """Download an approved plan's cells from OpenAlex (decision agenda 4.8; needs the API key).

    Each cell's works and their metadata are written under the word's token; cells already
    written are passed over, so a run stopped by the daily budget resumes. Register the trees
    with dvc add afterwards. A trial (--limit) writes under --out.
    """
    if limit is not None and out is None:
        raise click.UsageError("a trial (--limit) writes under --out, never the catalog's trees")
    run_on_command_line(
        "download-abstracts",
        catalog_file,
        lambda catalog, progress, console: run_download_abstracts(
            catalog, plan_file, limit, out, progress=progress, console=console
        ),
    )


def run_download_abstracts(
    catalog: CatalogConfig,
    plan_file: Path,
    limit: int | None,
    out: Path | None,
    *,
    progress: Progress,
    console: Console,
) -> dict[str, int]:
    """Check the plan against the word table and carry it out; the counts, for the run log."""
    corpus = CorpusSelection()
    words = load_words(catalog)
    rows = read_download_plan(plan_file)
    held_out = plan_file.resolve().parent == catalog.held_out_download_plans.path.resolve()
    check_download_plans(
        rows, words, fields=corpus.fields, decades=corpus.decades, held_out=held_out
    )
    roots = default_roots(catalog) if out is None else DownloadRoots(out / "raw", out / "metadata")
    result = download_plan(
        plan_file.stem,
        rows,
        words,
        OpenAlexClient(OpenAlexSettings().openalex_api_key),
        roots,
        fetched=datetime.datetime.now(tz=datetime.UTC).date(),
        limit=limit,
        progress=progress,
    )
    console.print(
        f"{result.written} cells written now ({result.works:,} works), "
        f"{result.already_written} already written"
        + ("; the daily budget is spent, run again to resume" if result.budget_exhausted else "")
    )
    return {
        "written": result.written,
        "already_written": result.already_written,
        "works": result.works,
    }
