"""DWUG EN's usages encoded into the benchmarks' vector store (inference step I2).

The release's usages (``evaluation.benchmarks``) are encoded with the same store as the corpus's
(``catalog.vectors``), under ``<benchmark_vectors>/<release>/``: one folder per DWUG word, each
usage keyed by DWUG's own identifier. The encoder reads DWUG's context with the target marked by
its offsets, as round U did. Only the identifiers the store lacks are encoded, in chunks saved as
parts, so a stopped run resumes and a second run encodes nothing.
"""

from __future__ import annotations

from interpretant.catalog.config import CatalogConfig
from interpretant.catalog.vectors import (
    build_encoder_folder,
    build_word_folder,
    check_vectors_manifest,
    find_missing_keys,
)
from interpretant.embeddings.encoders import Encoder
from interpretant.evaluation.benchmarks import read_dwug_identified_usages
from interpretant.pipelines.encoding import (
    EncodingResult,
    build_vectors_manifest,
    encode_keys,
    select_first_keys,
)
from interpretant.pipelines.progress import SILENT, Progress

DWUG_TEXT_POLICY = "DWUG's context, target marked by offsets"
# The release's own folder inside the unzipped archive
_DWUG_EN_FOLDER = "dwug_en"


def encode_benchmarks(
    catalog: CatalogConfig,
    encoder: Encoder,
    *,
    chunk_size: int,
    limit: int | None = None,
    progress: Progress = SILENT,
) -> EncodingResult:
    """Encode every DWUG EN usage the store lacks, word by word, in chunks.

    With ``limit`` (a trial), only the first missing usages are encoded, in word then identifier
    order.

    Raises:
        FileNotFoundError: if the release holds no usages.
        ValueError: if the store's manifest differs from the encoder's, a word has two usages
            under one identifier, or a word's name is not safe as a folder name.
    """
    release = catalog.dwug_en.path
    usages = read_dwug_identified_usages(release / _DWUG_EN_FOLDER)
    if not usages:
        raise FileNotFoundError(f"no DWUG usages under {release / _DWUG_EN_FOLDER}")
    spec = encoder.spec
    encoder_folder = build_encoder_folder(
        catalog.benchmark_vectors.path / release.name, spec.name, spec.revision
    )
    check_vectors_manifest(encoder_folder, build_vectors_manifest(spec, DWUG_TEXT_POLICY))
    folders = {word: build_word_folder(encoder_folder, word) for word in sorted(usages)}
    missing = select_first_keys(
        {word: find_missing_keys(folder, sorted(usages[word])) for word, folder in folders.items()},
        limit,
    )
    # The label carries no colon: the dashboard reads a progress line as "<label>: done/total"
    progress.stage("encoding benchmark usages", total=sum(len(keys) for keys in missing.values()))
    encoded = 0
    for word, keys in missing.items():
        encoded += encode_keys(
            encoder,
            folders[word],
            {key: usages[word][key] for key in keys},
            chunk_size=chunk_size,
            progress=progress,
        )
    return EncodingResult(
        needed=sum(len(by_identifier) for by_identifier in usages.values()),
        encoded=encoded,
        words=len(folders),
    )
