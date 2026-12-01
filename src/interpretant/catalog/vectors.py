"""The vector store (decision agenda 4.6): each encoder's vectors of the usages, word by word.

``<root>/encoder=<name>-<revision's first 8 characters>/word=<token>/part-NNNNN.parquet``: one
folder per encoder and its weights, one per word inside it, read by Polars' hive partitioning.
A word's folder is named by its download token (``Word.download_token``), so a held-out word's
shows only its sealed hex digits. Each row is one content key and its vector as 16-bit floats,
read back as 32-bit ones. Parts are only ever added, so a stopped encoding resumes, and encoding
adds only the keys a word lacks. A new encoder or new weights write a new folder and never read
the old one, since the content key covers the text, not the model.

Each encoder's folder keeps a manifest of what its vectors depend on (the model, its revision, its
window, the float type and the text policy), written once; a run with another one is refused.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from interpretant.catalog.parts import PART_NAME

STORED_FLOAT_TYPE = pl.Float16
LOADED_FLOAT_TYPE = pl.Float32
_REVISION_CHARACTERS = 8
_PART_PREFIX = "part-"
_SUFFIX = ".parquet"
_MANIFEST = "manifest.json"


def build_encoder_folder(root: Path, name: str, revision: str) -> Path:
    """An encoder's folder in the store: ``encoder=<name>-<revision's first 8 characters>``.

    Raises:
        ValueError: if the name or the revision is not safe as a folder name.
    """
    label = f"{name}-{revision[:_REVISION_CHARACTERS]}"
    if not PART_NAME.match(label):
        raise ValueError(f"encoder label {label!r} must match {PART_NAME.pattern}")
    return root / f"encoder={label}"


def build_word_folder(encoder_folder: Path, token: str) -> Path:
    """A word's folder inside an encoder's: ``word=<token>``.

    Raises:
        ValueError: if the token is not safe as a folder name.
    """
    if not PART_NAME.match(token):
        raise ValueError(f"word token {token!r} must match {PART_NAME.pattern}")
    return encoder_folder / f"word={token}"


def build_vectors_columns(dimensions: int, float_type: type[pl.DataType]) -> pl.Schema:
    """The columns of a word's vectors: a content key, and a vector of ``dimensions`` floats."""
    return pl.Schema({"content_key": pl.String(), "vector": pl.Array(float_type, dimensions)})


def save_vectors_part(
    word_folder: Path, content_keys: Sequence[str], vectors: NDArray[np.floating[Any]]
) -> Path:
    """Add one chunk of a word's vectors as its next part, through a partial file.

    ``vectors`` has one row per key, in the keys' order; it is stored as 16-bit floats.

    Raises:
        ValueError: if the chunk is empty, its keys and rows differ in number, a key appears twice,
            or a vector does not fit in 16-bit floats; nothing is written.
    """
    if not content_keys:
        raise ValueError("a part of the vector store holds at least one vector")
    if vectors.ndim != 2 or vectors.shape[0] != len(content_keys):
        raise ValueError(f"{len(content_keys)} keys and vectors of shape {vectors.shape}")
    if len(set(content_keys)) != len(content_keys):
        raise ValueError("a key appears twice in one part of the vector store")
    stored = vectors.astype(np.float16)
    if not np.isfinite(stored).all():
        raise ValueError("a vector does not fit in 16-bit floats")
    columns = build_vectors_columns(vectors.shape[1], STORED_FLOAT_TYPE)
    table = pl.DataFrame({"content_key": list(content_keys), "vector": stored}, schema=columns)
    word_folder.mkdir(parents=True, exist_ok=True)
    numbers = [int(path.stem.removeprefix(_PART_PREFIX)) for path in _parts(word_folder)]
    target = word_folder / f"{_PART_PREFIX}{max(numbers, default=-1) + 1:05d}{_SUFFIX}"
    staging = target.with_suffix(f"{_SUFFIX}.partial")
    table.write_parquet(staging)
    staging.replace(target)
    return target


def load_vectors(word_folder: Path) -> pl.DataFrame:
    """A word's vectors, one row per content key, as 32-bit floats, sorted by key.

    Raises:
        FileNotFoundError: if the word has no vector stored.
        TypeError: if the vectors are not a fixed-size array.
        ValueError: if two rows hold the same key.
    """
    parts = _parts(word_folder)
    if not parts:
        raise FileNotFoundError(f"no vectors stored under {word_folder}")
    vectors = pl.read_parquet(parts)
    stored_type = vectors.schema["vector"]
    if not isinstance(stored_type, pl.Array):
        raise TypeError(f"{word_folder.name}: the vectors are {stored_type}, not an array")
    if vectors["content_key"].is_duplicated().any():
        raise ValueError(f"{word_folder.name}: two parts hold the same content key")
    columns = build_vectors_columns(stored_type.size, LOADED_FLOAT_TYPE)
    return vectors.cast(columns).sort("content_key")


def find_missing_keys(word_folder: Path, content_keys: Iterable[str]) -> list[str]:
    """The keys the word has no vector for, each once, in the order given."""
    parts = _parts(word_folder)
    stored = set(pl.read_parquet(parts, columns=["content_key"])["content_key"]) if parts else set()
    missing: list[str] = []
    for key in content_keys:
        if key not in stored:
            missing.append(key)
            stored.add(key)
    return missing


def read_vectors_manifest(encoder_folder: Path) -> dict[str, Any]:
    """An encoder folder's manifest, empty when there is none yet."""
    path = encoder_folder / _MANIFEST
    if not path.exists():
        return {}
    manifest: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return manifest


def write_vectors_manifest(encoder_folder: Path, manifest: Mapping[str, Any]) -> Path:
    """Write an encoder folder's manifest, through a partial file."""
    path = encoder_folder / _MANIFEST
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f"{path.name}.partial")
    partial.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    partial.replace(path)
    return path


def check_vectors_manifest(encoder_folder: Path, manifest: Mapping[str, Any]) -> None:
    """Write the encoder folder's manifest if it has none; refuse one that differs.

    Raises:
        ValueError: if the saved manifest differs, naming what changed.
    """
    saved = read_vectors_manifest(encoder_folder)
    if not saved:
        write_vectors_manifest(encoder_folder, manifest)
        return
    changed = sorted(
        key for key in manifest.keys() | saved.keys() if manifest.get(key) != saved.get(key)
    )
    if changed:
        raise ValueError(
            f"the vectors under {encoder_folder} were encoded with another {', '.join(changed)}; "
            "a changed encoder or text writes a new folder, never into this one"
        )


def _parts(folder: Path) -> list[Path]:
    return sorted(folder.glob(f"{_PART_PREFIX}*{_SUFFIX}")) if folder.exists() else []
