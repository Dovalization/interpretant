"""The samples' usages encoded into the vector store (inference step I2; decision agenda 4.4-4.6).

Each distinct content key of a word's samples is read once: one of its usages gives its work and
part, the abstract's text gives the sentence ``text[sentence_start:sentence_end]``, and the target's
offsets are made relative to it. The encoder reads that raw sentence with the target marked by its
offsets (the text policy the store's manifest records); the content key recomputed from them must
equal the stored one, or the stage stops. Only the keys the store lacks are encoded, in chunks,
each saved as the word's next part, so a stopped run resumes and a second run encodes nothing. The
encoder is passed in, so tests run a fake.
"""

from __future__ import annotations

from typing import Any

import polars as pl

from interpretant.catalog.abstracts import load_abstracts_part
from interpretant.catalog.config import CatalogConfig
from interpretant.catalog.samples import load_samples
from interpretant.catalog.vectors import (
    build_encoder_folder,
    build_word_folder,
    check_vectors_manifest,
    find_missing_keys,
)
from interpretant.catalog.words import load_words
from interpretant.embeddings.encoders import Encoder, Usage
from interpretant.pipelines.encoding import (
    EncodingResult,
    build_vectors_manifest,
    encode_keys,
    select_first_keys,
)
from interpretant.pipelines.progress import SILENT, Progress
from interpretant.usages.identifiers import build_content_key

TEXT_POLICY = "the usage's raw sentence, target marked by offsets"
_USAGE_COLUMNS = [
    "word",
    "content_key",
    "work_id",
    "part",
    "sentence_start",
    "sentence_end",
    "target_start",
    "target_end",
]


def encode_usages(
    catalog: CatalogConfig,
    encoder: Encoder,
    *,
    chunk_size: int,
    limit: int | None = None,
    progress: Progress = SILENT,
) -> EncodingResult:
    """Encode every sampled content key the store lacks, word by word, in chunks.

    With ``limit`` (a trial), only the first missing keys are encoded, in word then key order.

    Raises:
        FileNotFoundError: if the samples, a word table or an abstracts part is missing.
        ValueError: if the store's manifest differs from the encoder's, a sampled word is not in
            the word table, a usage's work is not in its part, or a content key does not
            recompute from its sentence and offsets.
    """
    spec = encoder.spec
    encoder_folder = build_encoder_folder(catalog.vectors.path, spec.name, spec.revision)
    check_vectors_manifest(encoder_folder, build_vectors_manifest(spec, TEXT_POLICY))
    usages = find_distinct_usages(load_samples(catalog))
    tokens = find_word_tokens(catalog, usages["word"].unique().to_list())
    folders = {word: build_word_folder(encoder_folder, token) for word, token in tokens.items()}
    missing = select_first_keys(
        {
            word: find_missing_keys(folders[word], table["content_key"].to_list())
            for (word,), table in usages.group_by("word", maintain_order=True)
        },
        limit,
    )
    progress.stage("reading the sentences")
    wanted = usages.join(
        pl.DataFrame(
            [(word, key) for word, keys in missing.items() for key in keys],
            schema={"word": pl.String(), "content_key": pl.String()},
            orient="row",
        ),
        on=["word", "content_key"],
        how="semi",
    )
    sentences = read_sentences(catalog, wanted)
    # The label carries no colon: the dashboard reads a progress line as "<label>: done/total"
    progress.stage("encoding usages", total=sum(len(keys) for keys in missing.values()))
    encoded = 0
    for word, keys in missing.items():
        encoded += encode_keys(
            encoder,
            folders[word],
            {key: sentences[word, key] for key in keys},
            chunk_size=chunk_size,
            progress=progress,
        )
    return EncodingResult(needed=usages.height, encoded=encoded, words=len(folders))


def find_distinct_usages(samples: pl.DataFrame) -> pl.DataFrame:
    """One usage per word and content key, sorted: the samples share one vector per key."""
    return (
        samples.select(_USAGE_COLUMNS)
        .sort("word", "content_key", "work_id", "part")
        .unique(["word", "content_key"], keep="first", maintain_order=True)
    )


def find_word_tokens(catalog: CatalogConfig, words: list[str]) -> dict[str, str]:
    """Each word's download token (``Word.download_token``), which names its folder in the store.

    Raises:
        ValueError: if a word is not in the word table.
    """
    tokens = {word.lemma: word.download_token for word in load_words(catalog)}
    unknown = sorted(set(words) - set(tokens))
    if unknown:
        raise ValueError(f"{len(unknown)} sampled words are not in the word table")
    return {word: tokens[word] for word in sorted(words)}


def read_sentences(catalog: CatalogConfig, usages: pl.DataFrame) -> dict[tuple[str, str], Usage]:
    """Each usage's sentence with the target's offsets in it, by word and content key.

    Raises:
        ValueError: if a usage's work is not in its part, or its content key does not recompute
            from the sentence and the offsets.
    """
    sentences: dict[tuple[str, str], Usage] = {}
    for (part,), in_part in usages.group_by("part", maintain_order=True):
        works = in_part["work_id"].unique().to_list()
        texts = dict(
            load_abstracts_part(catalog, str(part), ["work_id", "text"])
            .filter(pl.col("work_id").is_in(works))
            .iter_rows()
        )
        for row in in_part.iter_rows(named=True):
            if row["work_id"] not in texts:
                raise ValueError(f"a sampled work is not in the abstracts part {part}")
            sentences[row["word"], row["content_key"]] = _cut_sentence(texts[row["work_id"]], row)
    return sentences


def _cut_sentence(text: str, row: dict[str, Any]) -> Usage:
    sentence = text[row["sentence_start"] : row["sentence_end"]]
    start = row["target_start"] - row["sentence_start"]
    end = row["target_end"] - row["sentence_start"]
    if build_content_key(sentence, start, end) != row["content_key"]:
        raise ValueError(
            f"the content key {row['content_key']} does not recompute from its sentence and "
            f"offsets in {row['work_id']}"
        )
    return Usage(sentence, start, end)
