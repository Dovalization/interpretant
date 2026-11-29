"""The raw abstracts: the regular OpenAlex samples and the word downloads, one file per cell.

A regular cell is ``<field>/<decade>.jsonl.gz`` under the raw abstracts' path; a word download's
cell is ``<token>/<field>/<decade>.jsonl.gz`` under the downloads' path (``catalog.downloads``).
One work per line with the names the download wrote (``id``, ``year``, ``type``, ``authors``,
``abstract``). Downloads are registered, never regenerated (decision agenda 4.8), so the catalog
only reads them.
"""

from __future__ import annotations

import gzip
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from interpretant.catalog.config import CatalogConfig
from interpretant.catalog.parts import Part

_SUFFIX = ".jsonl.gz"
# The folder of the downloads' run manifests, beside the words' folders
MANIFESTS = "manifests"


class RawWork(BaseModel):
    """One work of a raw cell file."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    work_id: str = Field(alias="id", pattern=r"^https://openalex\.org/W\d+$")
    year: int
    document_type: str = Field(alias="type")
    author_ids: tuple[str, ...] = Field(alias="authors")
    text: str = Field(alias="abstract")


@dataclass(frozen=True, order=True)
class RawCell:
    """A field in a decade, as the raw files name it, and a downloaded word's token or none."""

    field: str
    decade: int
    token: str = ""

    @property
    def relative_path(self) -> Path:
        """The cell's file under its tree: ``<field>/<decade>`` or ``<token>/<field>/<decade>``."""
        cell = Path(self.field) / f"{self.decade}{_SUFFIX}"
        return Path(self.token) / cell if self.token else cell

    @property
    def part(self) -> Part:
        """The part of the corpus tables the cell's works go to."""
        return Part(self.field, self.decade, self.token)


def list_raw_cells(catalog: CatalogConfig, *, downloads: bool = False) -> list[RawCell]:
    """The cells that have a raw file, sorted by field, decade and token; downloads when asked."""
    cells = list_cells(catalog.raw_abstracts.path)
    if downloads:
        cells += list_cells(catalog.raw_downloads.path, downloads=True)
    return sorted(cells)


def list_cells(root: Path, *, downloads: bool = False) -> list[RawCell]:
    """The cells with a file under a tree: regular cells, or word downloads' cells."""
    if not downloads:
        return [
            RawCell(path.parent.name, int(path.name.removesuffix(_SUFFIX)))
            for path in root.glob(f"*/*{_SUFFIX}")
        ]
    return [
        RawCell(path.parent.name, int(path.name.removesuffix(_SUFFIX)), path.parent.parent.name)
        for path in root.glob(f"*/*/*{_SUFFIX}")
        if path.parent.parent.name != MANIFESTS
    ]


def load_raw_cell(catalog: CatalogConfig, cell: RawCell) -> Iterator[RawWork]:
    """One cell's works, each line checked as it is read.

    Raises:
        FileNotFoundError: if the cell has no raw file.
        pydantic.ValidationError: if a line is not a work record.
    """
    root = catalog.raw_downloads.path if cell.token else catalog.raw_abstracts.path
    with gzip.open(root / cell.relative_path, "rt", encoding="utf-8") as lines:
        for line in lines:
            yield RawWork.model_validate_json(line)
