"""The word downloads' files (decision agenda 4.8; docs/preprocessing_phase.md, step 8).

A download cell is a word's token, a field and a decade. Its works are
``<raw root>/<token>/<field>/<decade>.jsonl.gz`` in the raw cells' layout (``catalog.raw``), and
OpenAlex's record of each work is ``<metadata root>/<token>/<field>/<decade>.jsonl.gz`` in the
work metadata's layout (``catalog.metadata``), both written once from the same requests. Each
plan's run leaves a manifest, ``<raw root>/manifests/<plan>.json``. The trees are registered with
``dvc add`` and never regenerated; a trial writes them under another root.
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
from interpretant.catalog.parts import Part
from interpretant.catalog.raw import RawWork

_SUFFIX = ".jsonl.gz"
_MANIFESTS = "manifests"


@dataclass(frozen=True)
class DownloadRoots:
    """Where the downloads' works and metadata are written: the catalog's, or a trial's."""

    raw: Path
    metadata: Path


@dataclass(frozen=True, order=True)
class DownloadCell:
    """A word's downloaded cell: its token, field and decade."""

    token: str
    field: str
    decade: int

    @property
    def part(self) -> Part:
        """The part of the corpus tables its abstracts go to."""
        return Part(self.field, self.decade, self.token)


def default_roots(catalog: CatalogConfig) -> DownloadRoots:
    """The catalog's download trees."""
    return DownloadRoots(raw=catalog.raw_downloads.path, metadata=catalog.download_metadata.path)


def list_download_cells(roots: DownloadRoots) -> list[DownloadCell]:
    """The cells that have a works file, sorted by token, field and decade."""
    return sorted(
        DownloadCell(
            path.parent.parent.name, path.parent.name, int(path.name.removesuffix(_SUFFIX))
        )
        for path in roots.raw.glob(f"*/*/*{_SUFFIX}")
        if path.parent.parent.name != _MANIFESTS
    )


def has_download_cell(roots: DownloadRoots, cell: DownloadCell) -> bool:
    """Whether the cell's works file exists."""
    return _path(roots.raw, cell).exists()


def save_download_cell(
    roots: DownloadRoots,
    cell: DownloadCell,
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
    _write_lines(_path(roots.metadata, cell), metadata)
    _write_lines(_path(roots.raw, cell), works)


def load_download_cell(roots: DownloadRoots, cell: DownloadCell) -> Iterator[RawWork]:
    """A cell's works, each checked as it is read.

    Raises:
        FileNotFoundError: if the cell is not written.
    """
    with gzip.open(_path(roots.raw, cell), "rt", encoding="utf-8") as lines:
        for line in lines:
            yield RawWork.model_validate_json(line)


def download_metadata_path(roots: DownloadRoots, cell: DownloadCell) -> Path:
    """The cell's metadata file."""
    return _path(roots.metadata, cell)


def save_download_manifest(roots: DownloadRoots, plan: str, manifest: Mapping[str, Any]) -> Path:
    """Write a plan's run manifest, replacing an earlier one of the same plan."""
    path = roots.raw / _MANIFESTS / f"{plan}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial")
    partial.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    partial.replace(path)
    return path


def _path(root: Path, cell: DownloadCell) -> Path:
    return root / cell.token / cell.field / f"{cell.decade}{_SUFFIX}"


def _write_lines(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial")
    with gzip.open(partial, "wt", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    partial.replace(path)
