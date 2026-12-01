"""The vector store (`catalog/vectors.py`): parts, the float types, missing keys, the manifest."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from interpretant.catalog.vectors import (
    build_encoder_folder,
    build_word_folder,
    check_vectors_manifest,
    find_missing_keys,
    load_vectors,
    read_vectors_manifest,
    save_vectors_part,
)
from interpretant.catalog.words import Word
from tests.junk_gate_records import SEALED

REVISION = "c9f85c6f05b85bc7c5014b5c23846f4467476263"
MANIFEST = {
    "model": "pierluigic/xl-lexeme",
    "revision": REVISION,
    "max_tokens": 128,
    "stored_float_type": "float16",
    "text_policy": "the usage's raw sentence, target marked by offsets",
}


def draw_vectors(count: int, dimensions: int = 16, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((count, dimensions)).astype(np.float32)


@pytest.fixture
def word_folder(tmp_path: Path) -> Path:
    encoder_folder = build_encoder_folder(tmp_path / "vectors", "xl-lexeme", REVISION)
    return build_word_folder(encoder_folder, "attention")


def test_the_folders_name_the_encoder_with_its_revision_and_the_word(tmp_path: Path) -> None:
    encoder_folder = build_encoder_folder(tmp_path, "xl-lexeme", REVISION)

    assert encoder_folder == tmp_path / "encoder=xl-lexeme-c9f85c6f"
    assert build_word_folder(encoder_folder, "attention").name == "word=attention"


def test_a_held_out_words_folder_shows_only_its_sealed_token(tmp_path: Path) -> None:
    word = Word(lemma="network", pos=("NOUN",), match="lemma", held_out=True, sealed_name=SEALED)

    folder = build_word_folder(tmp_path, word.download_token)

    assert folder.name == "word=h-0123456789ab"


def test_an_unsafe_token_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must match"):
        build_word_folder(tmp_path, "../attention")


def test_vectors_round_trip_through_16_bit_floats_and_load_as_32_bit(word_folder: Path) -> None:
    vectors = draw_vectors(5)
    keys = [f"key{number}" for number in range(5)]

    save_vectors_part(word_folder, keys, vectors)

    stored = pl.read_parquet(next(word_folder.glob("part-*.parquet")))
    assert stored.schema["vector"] == pl.Array(pl.Float16, 16)
    loaded = load_vectors(word_folder)
    assert loaded.schema == pl.Schema(
        {"content_key": pl.String(), "vector": pl.Array(pl.Float32, 16)}
    )
    assert loaded["content_key"].to_list() == keys
    np.testing.assert_allclose(loaded["vector"].to_numpy(), vectors, atol=1e-3, rtol=1e-3)


def test_each_chunk_is_added_as_the_next_part(word_folder: Path) -> None:
    save_vectors_part(word_folder, ["b", "c"], draw_vectors(2, seed=1))
    save_vectors_part(word_folder, ["a"], draw_vectors(1, seed=2))

    assert [path.name for path in sorted(word_folder.glob("part-*"))] == [
        "part-00000.parquet",
        "part-00001.parquet",
    ]
    assert load_vectors(word_folder)["content_key"].to_list() == ["a", "b", "c"]


def test_the_missing_keys_are_those_not_stored_each_once_in_order(word_folder: Path) -> None:
    assert find_missing_keys(word_folder, ["b", "a", "b"]) == ["b", "a"]

    save_vectors_part(word_folder, ["a", "c"], draw_vectors(2))

    assert find_missing_keys(word_folder, ["d", "c", "b", "a", "d"]) == ["d", "b"]


def test_two_parts_holding_one_key_are_refused_on_load(word_folder: Path) -> None:
    save_vectors_part(word_folder, ["a"], draw_vectors(1))
    save_vectors_part(word_folder, ["a"], draw_vectors(1, seed=3))

    with pytest.raises(ValueError, match="two parts hold the same content key"):
        load_vectors(word_folder)


def test_a_word_with_no_vectors_cannot_be_loaded(word_folder: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no vectors stored"):
        load_vectors(word_folder)


@pytest.mark.parametrize(
    ("keys", "vectors", "message"),
    [
        ([], np.zeros((0, 4), dtype=np.float32), "at least one vector"),
        (["a", "b"], draw_vectors(1), "2 keys and vectors of shape"),
        (["a", "a"], draw_vectors(2), "a key appears twice"),
        (["a"], np.full((1, 4), 1e6, dtype=np.float32), "does not fit in 16-bit floats"),
    ],
)
def test_a_malformed_chunk_is_refused_and_nothing_is_written(
    word_folder: Path, keys: list[str], vectors: np.ndarray, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        save_vectors_part(word_folder, keys, vectors)

    assert not word_folder.exists()


def test_the_manifest_is_written_once_and_a_differing_one_is_refused(tmp_path: Path) -> None:
    encoder_folder = build_encoder_folder(tmp_path, "xl-lexeme", REVISION)

    check_vectors_manifest(encoder_folder, MANIFEST)
    check_vectors_manifest(encoder_folder, MANIFEST)

    assert read_vectors_manifest(encoder_folder) == MANIFEST
    with pytest.raises(ValueError, match="encoded with another max_tokens, text_policy"):
        check_vectors_manifest(
            encoder_folder, MANIFEST | {"max_tokens": 512, "text_policy": "the whole abstract"}
        )
    assert read_vectors_manifest(encoder_folder) == MANIFEST


def test_a_partial_part_left_by_a_stopped_run_is_not_read(word_folder: Path) -> None:
    written = save_vectors_part(word_folder, ["a"], draw_vectors(1))
    shutil.copy(written, word_folder / "part-00001.parquet.partial")

    assert load_vectors(word_folder).height == 1
    assert save_vectors_part(word_folder, ["b"], draw_vectors(1)).name == "part-00001.parquet"
