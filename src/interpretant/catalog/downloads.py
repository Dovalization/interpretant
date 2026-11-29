"""The word downloads' files (decision agenda 4.8; docs/preprocessing_phase.md, step 8).

A download cell is a raw cell with a word's token (``catalog.raw.RawCell``). Its works are
``<raw root>/<token>/<field>/<decade>.jsonl.gz`` in the raw cells' layout, and OpenAlex's record of
each work is ``<metadata root>/<token>/<field>/<decade>.jsonl.gz`` in the work metadata's layout
(``catalog.metadata``), both written once from the same requests. Each plan leaves a manifest,
``<raw root>/manifests/<plan>.json``, which holds a record of every cell its runs wrote. The trees
are registered with ``dvc add`` and never regenerated; a trial writes them under another root.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from interpretant.catalog.config import CatalogConfig
from interpretant.catalog.metadata import WorkMetadata
from interpretant.catalog.raw import MANIFESTS, RawCell, RawWork, list_cells


@dataclass(frozen=True)
class DownloadRoots:
    """Where the downloads' works and metadata are written: the catalog's, or a trial's."""

    raw: Path
    metadata: Path


def default_roots(catalog: CatalogConfig) -> DownloadRoots:
    """The catalog's download trees."""
    return DownloadRoots(raw=catalog.raw_downloads.path, metadata=catalog.download_metadata.path)


def list_download_cells(roots: DownloadRoots) -> list[RawCell]:
    """The cells that have a works file, sorted by field, decade and token."""
    return sorted(list_cells(roots.raw, downloads=True))


def has_download_cell(roots: DownloadRoots, cell: RawCell) -> bool:
    """Whether the cell's works file exists."""
    return (roots.raw / cell.relative_path).exists()


def save_download_cell(
    roots: DownloadRoots,
    cell: RawCell,
    works: Sequence[Mapping[str, Any]],
    metadata: Sequence[Mapping[str, Any]],
) -> None:
    """Write a cell's works and their metadata, each checked first, each through a partial file.

    Raises:
        FileExistsError: if the cell is already written (downloads are never redone).
        pydantic.ValidationError: if a work or a metadata record is malformed; nothing is written.
    """
    if has_download_cell(roots, cell):
        raise FileExistsError(
            f"the cell {cell.token} {cell.field} {cell.decade} is already written"
        )
    for work in works:
        RawWork.model_validate(work)
    for record in metadata:
        WorkMetadata.model_validate(record)
    _write_lines(roots.metadata / cell.relative_path, metadata)
    _write_lines(roots.raw / cell.relative_path, works)


def load_download_cell(roots: DownloadRoots, cell: RawCell) -> Iterator[RawWork]:
    """A cell's works, each checked as it is read.

    Raises:
        FileNotFoundError: if the cell is not written.
    """
    with gzip.open(roots.raw / cell.relative_path, "rt", encoding="utf-8") as lines:
        for line in lines:
            yield RawWork.model_validate_json(line)


def download_metadata_path(roots: DownloadRoots, cell: RawCell) -> Path:
    """The cell's metadata file."""
    return roots.metadata / cell.relative_path


def load_download_manifest_cells(roots: DownloadRoots, plan: str) -> list[dict[str, Any]]:
    """The cells the plan's earlier runs recorded, each with its fetch date; none before a run.

    A record written before cells carried their own date takes its manifest's.
    """
    path = roots.raw / MANIFESTS / f"{plan}.json"
    if not path.exists():
        return []
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return [{"fetched": manifest["fetched"]} | cell for cell in manifest["cells"]]


def save_download_manifest(roots: DownloadRoots, plan: str, manifest: Mapping[str, Any]) -> Path:
    """Write a plan's manifest, replacing the file; the caller keeps the earlier runs' cells."""
    path = roots.raw / MANIFESTS / f"{plan}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial")
    partial.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    partial.replace(path)
    return path


def _write_lines(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial")
    with gzip.open(partial, "wt", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    partial.replace(path)
