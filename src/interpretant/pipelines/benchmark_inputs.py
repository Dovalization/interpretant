"""What step I3's two stages read: DWUG EN 3.0.0's usages with the vectors stored for 2.0.1.

The benchmarks' store keeps DWUG EN's vectors under the release they were encoded from, 2.0.1
(``encode_benchmarks``). 3.0.0 holds the same usages with more judgments, so its usages take 2.0.1's
vectors once every usage's identifier, context and target span is checked identical; nothing is
encoded again.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from interpretant.catalog.config import CatalogConfig
from interpretant.catalog.vectors import (
    build_encoder_folder,
    build_word_folder,
    check_vectors_manifest,
    load_vectors,
)
from interpretant.embeddings.encoders import XL_LEXEME_SPEC
from interpretant.evaluation.benchmarks import read_dwug_identified_usages
from interpretant.pipelines.encode_benchmarks import DWUG_TEXT_POLICY
from interpretant.pipelines.encoding import build_vectors_manifest

# The release's own folder inside each unzipped archive
DWUG_EN_FOLDER = "dwug_en"


class ReleaseMismatchError(ValueError):
    """DWUG EN 3.0.0's usages differ from those 2.0.1's stored vectors encode."""


def find_dwug_root(release: Path) -> Path:
    """The release's folder inside its unzipped archive."""
    return release / DWUG_EN_FOLDER


def load_dwug_vectors(catalog: CatalogConfig) -> dict[str, dict[str, NDArray[np.float32]]]:
    """Each DWUG EN word's stored vectors by usage identifier, as 32-bit floats.

    Raises:
        ReleaseMismatchError: if 3.0.0's usages are not exactly 2.0.1's.
        ValueError: if the store's manifest is not the encoder's.
        KeyError: if the store lacks a usage's vector.
    """
    encoded = read_dwug_identified_usages(find_dwug_root(catalog.dwug_en.path))
    current = read_dwug_identified_usages(find_dwug_root(catalog.dwug_en_3.path))
    if current != encoded:
        changed = sorted(set(current) ^ set(encoded)) or sorted(
            word for word in current if current[word] != encoded[word]
        )
        raise ReleaseMismatchError(f"DWUG EN 3.0.0's usages differ from 2.0.1's: {changed[:5]}")
    encoder_folder = build_encoder_folder(
        catalog.benchmark_vectors.path / catalog.dwug_en.path.name,
        XL_LEXEME_SPEC.name,
        XL_LEXEME_SPEC.revision,
    )
    check_vectors_manifest(encoder_folder, build_vectors_manifest(XL_LEXEME_SPEC, DWUG_TEXT_POLICY))
    vectors = {}
    for word in sorted(current):
        table = load_vectors(build_word_folder(encoder_folder, word))
        stored = dict(zip(table["content_key"].to_list(), table["vector"].to_numpy(), strict=True))
        missing = set(current[word]) - set(stored)
        if missing:
            raise KeyError(f"{word}: the store lacks {len(missing)} usages, e.g. {min(missing)}")
        vectors[word] = {identifier: stored[identifier] for identifier in current[word]}
    return vectors


def stack_periods(
    vectors: Mapping[str, NDArray[np.float32]], groupings: Mapping[str, int]
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """A word's vectors in its early (grouping 1) and late (grouping 2) periods, in row order."""
    early = [vectors[identifier] for identifier, period in groupings.items() if period == 1]
    late = [vectors[identifier] for identifier, period in groupings.items() if period == 2]
    return np.vstack(early), np.vstack(late)
