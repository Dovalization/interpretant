"""The ``score-usage-damage`` command: the damage detector over every drawn usage's sentence."""

from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console

from interpretant.catalog.config import CATALOG_FILE, CatalogConfig
from interpretant.catalog.usage_damage import default_root
from interpretant.cli.jobs import run_on_command_line
from interpretant.cli.score_records import DEFAULT_HOST
from interpretant.pipelines.judge_ollama import build_http_transport
from interpretant.pipelines.params import DamageSettings
from interpretant.pipelines.progress import Progress
from interpretant.pipelines.score_usage_damage import score_usage_damage


@click.command("score-usage-damage")
@click.option(
    "--catalog",
    "catalog_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=CATALOG_FILE,
    show_default=True,
    help="The catalog file naming the inputs and outputs.",
)
@click.option(
    "--host",
    default=DEFAULT_HOST,
    show_default=True,
    help="The Ollama server; its address is never written to a file.",
)
@click.option(
    "--limit",
    type=click.IntRange(min=1),
    default=None,
    help="A trial: score only the first usages, with no cut and no scores written.",
)
@click.option(
    "--out",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="A trial's folder in place of the catalog's usage_damage_decisions.",
)
def score_usage_damage_command(
    catalog_file: Path, host: str, limit: int | None, out: Path | None
) -> None:
    """Score every drawn usage's sentence for damage with the decision model.

    The model (params.yaml's junk_gate.damage) answers the codebook's damage question about each
    sentence; L's usages then give the cut at or above which a usage is OCR-heavy
    (docs/junk_gate.md, the revision of the OCR check). A stopped run resumes. Progress is shown
    live: a bar in a terminal, a line every half minute in a log file.
    """
    run_on_command_line(
        "score-usage-damage",
        catalog_file,
        lambda catalog, progress, console: run_score_usage_damage(
            catalog, host, limit, out, progress=progress, console=console
        ),
    )


def run_score_usage_damage(
    catalog: CatalogConfig,
    host: str,
    limit: int | None,
    out: Path | None,
    *,
    progress: Progress,
    console: Console,
) -> dict[str, int]:
    """Score the usages; the usages needed, scored now and OCR-heavy, for the run log."""
    settings = DamageSettings()
    root = out if out is not None else default_root(catalog)
    result = score_usage_damage(
        catalog, settings, build_http_transport(host), root=root, limit=limit, progress=progress
    )
    console.print(f"{settings.model}: {result.scored:,} of {result.needed:,} usages scored now")
    counts = {"needed": result.needed, "scored": result.scored}
    if result.check is not None and result.ocr_heavy is not None:
        console.print(
            f"on L: AUC {result.check.auc:.3f}, {result.check.auc_inside_groups:.3f} inside "
            f"decades; {result.ocr_heavy:,} usages are OCR-heavy"
        )
        counts["ocr_heavy"] = result.ocr_heavy
    return counts
