"""Datasets saved in parts: one file per input cell or download, named safely.

A part of the corpus tables holds a field's abstracts in a decade. A regular sample's part is
``<field>_<decade>`` (``ai_2010``); a word download's part adds the word's token,
``<field>_<decade>.<token>`` (``ai_2010.attention``), and its abstracts' source is
``download:<token>`` (decision agenda 4.8; docs/preprocessing_phase.md, step 8). A token is the
word's lemma with spaces made hyphens, or ``h-`` and a held-out word's sealed hex digits, so no part
name, source or path shows a held-out word (``Word.download_token``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

PART_NAME = re.compile(r"^[a-z0-9][a-z0-9_.-]*$")
# A part of the corpus tables: field, decade and, for a download, the word's token
_CORPUS_PART = re.compile(
    r"^(?P<field>[a-z]+)_(?P<decade>\d{4})(?:\.(?P<token>[a-z0-9][a-z0-9-]*))?$"
)
# The source of the regular OpenAlex samples, as the abstracts table records it
REGULAR_SOURCE = "regular"
DOWNLOAD_SOURCE_PREFIX = "download:"
# In place of a field's code: the whole corpus, each work once (a comparison over all fields, and
# the usage pools' rows that count a work sampled for several fields a single time)
ALL_FIELDS = "all"


@dataclass(frozen=True, order=True)
class Part:
    """A part of the corpus tables: a field in a decade, and a downloaded word's token or none.

    The empty token marks a regular sample's part; regular parts sort first.
    """

    field: str
    decade: int
    token: str = ""

    @property
    def name(self) -> str:
        """The part's name, such as ``ai_2010`` or ``ai_2010.attention``."""
        base = f"{self.field}_{self.decade}"
        return f"{base}.{self.token}" if self.token else base

    @property
    def source(self) -> str:
        """The source its abstracts record: ``regular`` or ``download:<token>``."""
        return f"{DOWNLOAD_SOURCE_PREFIX}{self.token}" if self.token else REGULAR_SOURCE

    @property
    def is_download(self) -> bool:
        """Whether the part holds a word download rather than a regular sample."""
        return bool(self.token)


def read_source_token(source: str) -> str:
    """The downloaded word's token in a source; the empty token for the regular samples."""
    if source.startswith(DOWNLOAD_SOURCE_PREFIX):
        return source.removeprefix(DOWNLOAD_SOURCE_PREFIX)
    return ""


def parse_part(name: str) -> Part:
    """The part a name gives.

    Raises:
        ValueError: if the name is not ``<field>_<decade>`` or ``<field>_<decade>.<token>``.
    """
    match = _CORPUS_PART.fullmatch(name)
    if match is None:
        raise ValueError(f"{name!r} is not <field>_<decade> or <field>_<decade>.<token>")
    return Part(match["field"], int(match["decade"]), match["token"] or "")


def sort_regular_first(names: Iterable[str]) -> list[str]:
    """The part names sorted, every regular sample's part before any download's.

    A stage that reads a work or a usage "in its first part" then reads it from the regular
    samples whenever they hold it.
    """
    return sorted(names, key=lambda name: (parse_part(name).is_download, name))


def part_path(folder: Path, part: str, suffix: str) -> Path:
    """The file of one part, such as ``ai_2010``: lowercase letters, digits, ``_``, ``.``, ``-``.

    Raises:
        ValueError: if the part name is not safe as a file name.
    """
    if not PART_NAME.match(part):
        raise ValueError(f"part name {part!r} must match {PART_NAME.pattern}")
    return folder / f"{part}{suffix}"
