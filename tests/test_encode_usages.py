"""The encoding stages with a fake encoder: the samples' usages and DWUG EN into the vector store.

The fake encoder's vector of a usage is drawn from a hash of its text and the target's offsets, so
a vector can be checked against the sentence the stage cut. The samples are drawn from the junk
gate's synthetic sentences: *attention* in AI, the 1990s against 2005, every usage drawn, and the
held-out word beside it.
"""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest
from click.testing import CliRunner
from numpy.typing import NDArray

from interpretant.catalog.abstracts import load_abstracts, save_abstracts
from interpretant.catalog.comparisons import COLUMNS, Comparison
from interpretant.catalog.config import CatalogConfig, read_catalog
from interpretant.catalog.junk_gate_tables import JUNK_EXCLUSIONS_COLUMNS, save_junk_exclusions
from interpretant.catalog.samples import load_samples, save_samples
from interpretant.catalog.usage_damage import USAGE_DAMAGE_SCORES_COLUMNS, save_usage_damage_scores
from interpretant.catalog.usages import USAGES_COLUMNS, save_usages
from interpretant.catalog.vectors import (
    build_encoder_folder,
    build_word_folder,
    load_vectors,
    read_vectors_manifest,
)
from interpretant.cli import encode_usages as encode_usages_cli
from interpretant.embeddings.encoders import EncoderSpec, Usage
from interpretant.pipelines.draw_samples import draw_samples
from interpretant.pipelines.encode_benchmarks import encode_benchmarks
from interpretant.pipelines.encode_usages import TEXT_POLICY, encode_usages
from interpretant.pipelines.params import CorpusSelection, DetectChangeSettings
from interpretant.usages.identifiers import build_content_key
from tests.abstracts_tables import abstract_row, abstracts_table
from tests.junk_gate_records import PROSE, SEALED, build_usage, write_words

REPOSITORY = Path(__file__).resolve().parents[1]
SPEC = EncoderSpec(
    name="fake",
    model="tests/fake",
    revision="0123456789abcdef",
    max_tokens=64,
    stored_float_type="float16",
)
DIMENSIONS = 8
COMPARISONS = [
    Comparison(
        comparison="attention-ai-1990",
        target="attention",
        field="ai",
        early=1990,
        late=2000,
        n=500,
        purpose="documented_change",
        evidence="a source",
    ),
    Comparison(
        comparison=f"{SEALED}-ai-1990",
        target="network",
        field="ai",
        early=1990,
        late=2000,
        n=5,
        purpose="held_out_change",
        evidence="arrival",
    ),
]


def fake_vector(usage: Usage) -> NDArray[np.float32]:
    digest = hashlib.sha256(f"{usage.start}:{usage.end}:{usage.text}".encode()).digest()
    return np.frombuffer(digest[:DIMENSIONS], dtype=np.uint8).astype(np.float32) / 255


@dataclass
class HashingEncoder:
    """A fake encoder: a vector per usage from a hash of its text; the batches it was given."""

    spec: EncoderSpec = SPEC
    batches: list[list[Usage]] = field(default_factory=list)

    def encode(self, usages: Sequence[Usage]) -> NDArray[np.float32]:
        self.batches.append(list(usages))
        return np.stack([fake_vector(usage) for usage in usages])


class EncoderStoppedError(RuntimeError):
    """The run stopped, as a lost GPU or a killed job stops it."""


@dataclass
class StoppingEncoder(HashingEncoder):
    """A fake encoder that stops the run at its ``calls_before_stop + 1``-th batch."""

    calls_before_stop: int = 1

    def encode(self, usages: Sequence[Usage]) -> NDArray[np.float32]:
        if len(self.batches) == self.calls_before_stop:
            raise EncoderStoppedError
        return super().encode(usages)


def write_comparisons(catalog: CatalogConfig) -> None:
    for path, comparison in zip(
        (catalog.comparisons.path, catalog.held_out_comparisons.path), COMPARISONS, strict=True
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        row = "\t".join(str(getattr(comparison, column)) for column in COLUMNS)
        path.write_text("\t".join(COLUMNS) + "\n" + row + "\n", encoding="utf-8")


def write_corpus(catalog: CatalogConfig) -> list[dict[str, Any]]:
    """Records 1 to 40 in the 1990s and 41 to 60 in 2005, each with its own middle sentence but
    records 50 to 60, which share one; every fifth also holds the held-out word."""
    usages: list[dict[str, Any]] = []
    for part, numbers in (("ai_1990", range(1, 41)), ("ai_2000", range(41, 61))):
        abstracts, part_usages = [], []
        for number in numbers:
            middle = f"Attention improves recall in every network of kind {min(number, 50)}."
            abstract = abstract_row(
                number,
                [PROSE[0], middle, PROSE[2]],
                year=1990 + number % 10 if number <= 40 else 2005,
            )
            abstracts.append(abstract)
            words = ("attention", "network") if number % 5 == 0 else ("attention",)
            part_usages += [build_usage(abstract, word) for word in words]
        save_abstracts(catalog, abstracts_table(abstracts), part)
        save_usages(catalog, pl.DataFrame(part_usages, schema=USAGES_COLUMNS), part)
        usages += part_usages
    return usages


@pytest.fixture
def sampled(tmp_path: Path) -> SimpleNamespace:
    shutil.copy(REPOSITORY / "catalog.yaml", tmp_path / "catalog.yaml")
    catalog = read_catalog(tmp_path / "catalog.yaml")
    write_words(catalog)
    usages = write_corpus(catalog)
    save_junk_exclusions(catalog, pl.DataFrame(schema=JUNK_EXCLUSIONS_COLUMNS))
    save_usage_damage_scores(
        catalog,
        pl.DataFrame(
            [
                (usage["work_id"], usage["word"], usage["content_key"], 0.1, False)
                for usage in usages
            ],
            schema=USAGE_DAMAGE_SCORES_COLUMNS,
            orient="row",
        ),
    )
    write_comparisons(catalog)
    draw_samples(
        catalog,
        DetectChangeSettings(sample_seed=3),
        CorpusSelection(fields=("ai",), decades=(1990, 2000)),
    )
    samples = load_samples(catalog)
    word_folder = build_word_folder(
        build_encoder_folder(catalog.vectors.path, SPEC.name, SPEC.revision), "attention"
    )
    return SimpleNamespace(
        catalog=catalog,
        catalog_file=tmp_path / "catalog.yaml",
        samples=samples,
        keys=set(samples["content_key"]),
        word_folder=word_folder,
    )


def test_every_sampled_key_gets_one_vector_of_its_sentence(sampled: SimpleNamespace) -> None:
    result = encode_usages(sampled.catalog, HashingEncoder(), chunk_size=5)

    vectors = load_vectors(sampled.word_folder)
    assert set(vectors["content_key"]) == sampled.keys
    # Records 50 to 60 share one sentence, so 60 usages hold 50 content keys
    assert len(sampled.keys) == 50
    assert (result.needed, result.encoded, result.words) == (50, 50, 1)
    texts = dict(load_abstracts(sampled.catalog).select("work_id", "text").collect().iter_rows())
    row = sampled.samples.row(0, named=True)
    sentence = texts[row["work_id"]][row["sentence_start"] : row["sentence_end"]]
    usage = Usage(
        sentence,
        row["target_start"] - row["sentence_start"],
        row["target_end"] - row["sentence_start"],
    )
    assert build_content_key(usage.text, usage.start, usage.end) == row["content_key"]
    assert usage.text[usage.start : usage.end] == "Attention"
    stored = vectors.filter(pl.col("content_key") == row["content_key"])["vector"].to_numpy()[0]
    np.testing.assert_allclose(stored, fake_vector(usage), atol=1e-3)


def test_each_content_key_is_encoded_once_in_chunks(sampled: SimpleNamespace) -> None:
    encoder = HashingEncoder()

    encode_usages(sampled.catalog, encoder, chunk_size=5)

    assert sum(len(batch) for batch in encoder.batches) == len(sampled.keys)
    assert max(len(batch) for batch in encoder.batches) == 5
    assert len(list(sampled.word_folder.glob("part-*.parquet"))) == len(encoder.batches)


def test_a_second_run_encodes_nothing(sampled: SimpleNamespace) -> None:
    encode_usages(sampled.catalog, HashingEncoder(), chunk_size=5)
    encoder = HashingEncoder()

    result = encode_usages(sampled.catalog, encoder, chunk_size=5)

    assert result.encoded == 0
    assert encoder.batches == []


def test_a_stopped_run_resumes_where_it_stopped(sampled: SimpleNamespace) -> None:
    with pytest.raises(EncoderStoppedError):
        encode_usages(sampled.catalog, StoppingEncoder(calls_before_stop=2), chunk_size=5)
    assert load_vectors(sampled.word_folder).height == 10

    result = encode_usages(sampled.catalog, HashingEncoder(), chunk_size=5)

    assert result.encoded == len(sampled.keys) - 10
    assert set(load_vectors(sampled.word_folder)["content_key"]) == sampled.keys


def test_a_trial_encodes_only_the_first_keys_and_the_next_run_the_rest(
    sampled: SimpleNamespace,
) -> None:
    trial = encode_usages(sampled.catalog, HashingEncoder(), chunk_size=5, limit=3)

    assert trial.encoded == 3
    assert load_vectors(sampled.word_folder).height == 3
    rest = encode_usages(sampled.catalog, HashingEncoder(), chunk_size=5)
    assert rest.encoded == len(sampled.keys) - 3


def test_a_content_key_that_does_not_recompute_is_refused(sampled: SimpleNamespace) -> None:
    shifted = sampled.samples.with_columns(pl.col("target_start") + 1)
    save_samples(sampled.catalog, shifted, {})

    with pytest.raises(ValueError, match="does not recompute from its sentence and offsets"):
        encode_usages(sampled.catalog, HashingEncoder(), chunk_size=5)
    assert not sampled.word_folder.exists()


def test_the_manifest_records_the_encoder_and_refuses_another(sampled: SimpleNamespace) -> None:
    encode_usages(sampled.catalog, HashingEncoder(), chunk_size=5)
    manifest = read_vectors_manifest(sampled.word_folder.parent)

    assert manifest == {
        "name": "fake",
        "model": "tests/fake",
        "revision": "0123456789abcdef",
        "max_tokens": 64,
        "stored_float_type": "float16",
        "text_policy": TEXT_POLICY,
    }
    wider = EncoderSpec("fake", "tests/fake", "0123456789abcdef", 512, "float16")
    with pytest.raises(ValueError, match="encoded with another max_tokens"):
        encode_usages(sampled.catalog, HashingEncoder(spec=wider), chunk_size=5)


def test_the_held_out_word_is_never_encoded(sampled: SimpleNamespace) -> None:
    encode_usages(sampled.catalog, HashingEncoder(), chunk_size=5)

    encoder_folder = sampled.word_folder.parent
    assert [folder.name for folder in encoder_folder.glob("word=*")] == ["word=attention"]


def test_the_command_runs_the_encoder_the_parameters_name(
    sampled: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[tuple[EncoderSpec, int, bool]] = []

    def build_fake(spec: EncoderSpec, batch_size: int, *, half: bool) -> HashingEncoder:
        built.append((spec, batch_size, half))
        return HashingEncoder()

    monkeypatch.setattr(encode_usages_cli, "XLLexeme", build_fake)

    result = CliRunner().invoke(
        encode_usages_cli.encode_usages_command,
        ["--catalog", str(sampled.catalog_file), "--limit", "4"],
    )

    assert result.exit_code == 0, result.output
    [(spec, batch_size, half)] = built
    assert (spec.name, batch_size, half) == ("xl-lexeme", 128, False)
    assert load_vectors(sampled.word_folder).height == 4


def write_dwug_release(folder: Path) -> None:
    """A two-word DWUG release: three usages of *fox* and two of *den*, in two groupings."""
    header = "lemma\tpos\tdate\tgrouping\tidentifier\tdescription\tcontext\tindexes_target_token\n"
    rows = {
        "fox_nn": [
            "fox_nn\tnn\t1850\t1\tfox-a\t \tthe quick fox ran\t10:13",
            "fox_nn\tnn\t1990\t2\tfox-b\t \ta fox ran\t2:5",
            'fox_nn\tnn\t1995\t2\tfox-c\t \tthe "sly" fox\t10:13',
        ],
        "den_nn": [
            "den_nn\tnn\t1850\t1\tden-a\t \ta den\t2:5",
            "den_nn\tnn\t1990\t2\tden-b\t \tthe den was empty\t4:7",
        ],
    }
    for word, lines in rows.items():
        (folder / "dwug_en" / "data" / word).mkdir(parents=True)
        (folder / "dwug_en" / "data" / word / "uses.csv").write_text(
            header + "\n".join(lines) + "\n", encoding="utf-8"
        )


def test_dwug_is_encoded_by_its_identifiers_one_folder_per_word(tmp_path: Path) -> None:
    shutil.copy(REPOSITORY / "catalog.yaml", tmp_path / "catalog.yaml")
    catalog = read_catalog(tmp_path / "catalog.yaml")
    write_dwug_release(catalog.dwug_en.path)

    result = encode_benchmarks(catalog, HashingEncoder(), chunk_size=2)

    encoder_folder = build_encoder_folder(
        catalog.benchmark_vectors.path / "dwug_en_2.0.1", SPEC.name, SPEC.revision
    )
    fox = load_vectors(build_word_folder(encoder_folder, "fox_nn"))
    assert fox["content_key"].to_list() == ["fox-a", "fox-b", "fox-c"]
    np.testing.assert_allclose(
        fox["vector"].to_numpy()[2], fake_vector(Usage('the "sly" fox', 10, 13)), atol=1e-3
    )
    assert load_vectors(build_word_folder(encoder_folder, "den_nn")).height == 2
    assert (result.needed, result.encoded, result.words) == (5, 5, 2)
    assert read_vectors_manifest(encoder_folder)["text_policy"] != TEXT_POLICY


def test_dwug_encoding_resumes_and_a_second_run_encodes_nothing(tmp_path: Path) -> None:
    shutil.copy(REPOSITORY / "catalog.yaml", tmp_path / "catalog.yaml")
    catalog = read_catalog(tmp_path / "catalog.yaml")
    write_dwug_release(catalog.dwug_en.path)

    trial = encode_benchmarks(catalog, HashingEncoder(), chunk_size=2, limit=3)
    rest = encode_benchmarks(catalog, HashingEncoder(), chunk_size=2)
    encoder = HashingEncoder()
    again = encode_benchmarks(catalog, encoder, chunk_size=2)

    assert (trial.encoded, rest.encoded, again.encoded) == (3, 2, 0)
    assert encoder.batches == []


def test_a_missing_dwug_release_is_refused(tmp_path: Path) -> None:
    shutil.copy(REPOSITORY / "catalog.yaml", tmp_path / "catalog.yaml")
    catalog = read_catalog(tmp_path / "catalog.yaml")

    with pytest.raises(FileNotFoundError, match="no DWUG usages"):
        encode_benchmarks(catalog, HashingEncoder(), chunk_size=2)
