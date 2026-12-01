"""What the two encoding stages share: the manifest, the trial's limit and the chunked encoding.

``encode_usages`` encodes the samples' usages and ``encode_benchmarks`` DWUG EN's, both into
``catalog.vectors``'s store with an encoder passed in.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from interpretant.catalog.vectors import save_vectors_part
from interpretant.embeddings.encoders import Encoder, EncoderSpec, Usage
from interpretant.pipelines.progress import SILENT, Progress


@dataclass(frozen=True)
class EncodingResult:
    """What an encoding run did: the keys needed, the keys encoded now, and the words."""

    needed: int
    encoded: int
    words: int


def build_vectors_manifest(spec: EncoderSpec, text_policy: str) -> dict[str, Any]:
    """What an encoder folder's vectors depend on: the encoder's spec and the text it reads."""
    return {**asdict(spec), "text_policy": text_policy}


def select_first_keys(missing: Mapping[str, list[str]], limit: int | None) -> dict[str, list[str]]:
    """The missing keys by word; with ``limit``, only the first, in word then key order."""
    if limit is None:
        return dict(missing)
    selected: dict[str, list[str]] = {}
    room = limit
    for word, keys in missing.items():
        selected[word] = keys[:room]
        room -= len(selected[word])
    return selected


def encode_keys(
    encoder: Encoder,
    word_folder: Path,
    usages: Mapping[str, Usage],
    *,
    chunk_size: int,
    progress: Progress = SILENT,
) -> int:
    """Encode the usages in chunks, each saved under its keys as the word's next part.

    Returns the usages encoded.

    Raises:
        ValueError: if the encoder returns other than one vector per usage
            (``save_vectors_part``); the chunks before it stay saved.
    """
    keys = list(usages)
    for start in range(0, len(keys), chunk_size):
        chunk = keys[start : start + chunk_size]
        vectors = encoder.encode([usages[key] for key in chunk])
        save_vectors_part(word_folder, chunk, vectors)
        progress.advance(len(chunk))
    return len(keys)
