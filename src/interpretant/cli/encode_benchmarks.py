"""The ``encode-benchmarks`` command: DWUG EN's usages encoded into the benchmarks' store."""

from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console

from interpretant.catalog.config import CATALOG_FILE, CatalogConfig
from interpretant.cli.jobs import run_on_command_line
from interpretant.embeddings.encoders import XL_LEXEME_SPEC, XLLexeme
from interpretant.pipelines.encode_benchmarks import encode_benchmarks
from interpretant.pipelines.params import EncodeUsagesSettings
from interpretant.pipelines.progress import Progress


@click.command("encode-benchmarks")
@click.option(
    "--catalog",
    "catalog_file",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=CATALOG_FILE,
    show_default=True,
    help="The catalog file naming the inputs and outputs.",
)
@click.option(
    "--limit",
    type=click.IntRange(min=1),
    default=None,
    help="A trial: encode only the first usages the store lacks.",
)
def encode_benchmarks_command(catalog_file: Path, limit: int | None) -> None:
    """Encode DWUG EN's usages the benchmarks' vector store lacks (inference step I2).

    The encoder (params.yaml's encode_usages) reads each usage's context with the target marked by
    its offsets, keyed by DWUG's identifier; each chunk is saved as a part, so a stopped run
    resumes. Progress is shown live: a bar in a terminal, a line every half minute in a log file.
    """
    run_on_command_line(
        "encode-benchmarks",
        catalog_file,
        lambda catalog, progress, console: run_encode_benchmarks(
            catalog, limit, progress=progress, console=console
        ),
    )


def run_encode_benchmarks(
    catalog: CatalogConfig, limit: int | None, *, progress: Progress, console: Console
) -> dict[str, int]:
    """Encode the benchmark; the usages needed, encoded now and the words, for the run log."""
    settings = EncodeUsagesSettings()
    encoder = XLLexeme(XL_LEXEME_SPEC, settings.batch_size, half=settings.half)
    result = encode_benchmarks(
        catalog, encoder, chunk_size=settings.chunk_size, limit=limit, progress=progress
    )
    console.print(
        f"{settings.encoder}: {result.encoded:,} of {result.needed:,} DWUG EN usages encoded now, "
        f"over {result.words} words"
    )
    return {"needed": result.needed, "encoded": result.encoded, "words": result.words}
