"""Step I3's two stages on a synthetic DWUG release with a vector store and a SemEval corpus."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy.stats import spearmanr

from interpretant.catalog.config import CatalogConfig
from interpretant.catalog.vectors import (
    build_encoder_folder,
    build_word_folder,
    save_vectors_part,
    write_vectors_manifest,
)
from interpretant.embeddings.encoders import XL_LEXEME_SPEC
from interpretant.evaluation.agreement import compute_word_measures
from interpretant.evaluation.benchmarks import dwug_graded_change, read_dwug_groupings
from interpretant.pipelines import plant_benchmark_changes as planting
from interpretant.pipelines import score_benchmark as scoring
from interpretant.pipelines.benchmark_inputs import (
    ReleaseMismatchError,
    load_dwug_vectors,
    stack_periods,
)
from interpretant.pipelines.encode_benchmarks import DWUG_TEXT_POLICY
from interpretant.pipelines.encoding import build_vectors_manifest
from interpretant.pipelines.params import BenchmarkMeasuresSettings
from tests.dwug_release import write_dwug_release

WORDS = {
    f"word{index}_nn": {0: (30, 30 - 3 * index), 1: (12, 12 + 3 * index), 2: (8, 4)}
    for index in range(7)
}
SETTINGS = BenchmarkMeasuresSettings(
    seed=5,
    shuffles=49,
    bootstrap_resamples=300,
    repeats=4,
    sample_sizes=[20],
    planted_usages=20,
    planted_shares=[0.0, 0.5],
    spread_rises=[0.05],
)


@pytest.fixture
def benchmark(catalog: CatalogConfig) -> CatalogConfig:
    """Both releases with the same usages, 2.0.1's vectors stored, and a SemEval corpus."""
    vectors = write_dwug_release(catalog.dwug_en.path / "dwug_en", WORDS, seed=1)
    write_dwug_release(catalog.dwug_en_3.path / "dwug_en", WORDS, seed=1)
    folder = build_encoder_folder(
        catalog.benchmark_vectors.path / catalog.dwug_en.path.name,
        XL_LEXEME_SPEC.name,
        XL_LEXEME_SPEC.revision,
    )
    write_vectors_manifest(folder, build_vectors_manifest(XL_LEXEME_SPEC, DWUG_TEXT_POLICY))
    for word, by_identifier in vectors.items():
        keys = sorted(by_identifier)
        save_vectors_part(
            build_word_folder(folder, word), keys, np.vstack([by_identifier[key] for key in keys])
        )
    semeval = catalog.semeval_en.path
    (semeval / "corpus1" / "lemma").mkdir(parents=True)
    (semeval / "corpus2" / "lemma").mkdir(parents=True)
    (semeval / "targets.txt").write_text("word0_nn\nword1_nn\n", encoding="utf-8")
    tokens = ["word0_nn", "word1_nn", *(f"word{index}" for index in range(2, 7))]
    early = " ".join(tokens)
    # In the late corpus the n-th word occurs n + 1 times a line, so each word's ratio differs
    late = " ".join(token for index, token in enumerate(tokens) for _ in range(index + 1))
    for corpus, line in (
        ("corpus1/lemma/ccoha1.txt.gz", early),
        ("corpus2/lemma/ccoha2.txt.gz", late),
    ):
        with gzip.open(semeval / corpus, "wt", encoding="utf-8") as handle:
            handle.write(f"the {line} end\n" * 10)
    return catalog


def synthetic_round_u(catalog: CatalogConfig) -> dict[str, float]:
    """The synthetic release's own agreements for J, APD and PRT, standing in for round U's."""
    vectors = load_dwug_vectors(catalog)
    root = catalog.dwug_en.path / "dwug_en"
    groupings = read_dwug_groupings(root)
    measures = compute_word_measures(
        {word: stack_periods(vectors[word], groupings[word]) for word in vectors}
    )
    gold = dwug_graded_change(root)
    words = sorted(gold)
    return {
        name: float(
            spearmanr([measures[w][name] for w in words], [gold[w] for w in words]).statistic
        )
        for name in ("j", "apd", "prt")
    }


def test_the_releases_must_hold_the_same_usages(benchmark: CatalogConfig) -> None:
    uses = benchmark.dwug_en_3.path / "dwug_en" / "data" / "word0_nn" / "uses.csv"
    uses.write_text(uses.read_text(encoding="utf-8").replace("a word0 here", "a word0 there", 1))

    with pytest.raises(ReleaseMismatchError):
        load_dwug_vectors(benchmark)


def test_score_benchmark_stops_when_round_u_is_not_reproduced(
    benchmark: CatalogConfig, tmp_path: Path
) -> None:
    with pytest.raises(scoring.RoundUCheckError):
        scoring.score_benchmark(
            benchmark, SETTINGS, table_path=tmp_path / "t.parquet", metrics_path=tmp_path / "m.json"
        )

    assert not (tmp_path / "m.json").exists()


def test_score_benchmark_writes_every_measure_and_the_baseline(
    benchmark: CatalogConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(scoring, "ROUND_U", synthetic_round_u(benchmark))

    result = scoring.score_benchmark(
        benchmark, SETTINGS, table_path=tmp_path / "t.parquet", metrics_path=tmp_path / "m.json"
    )

    metrics = json.loads((tmp_path / "m.json").read_text())
    assert result.words == metrics["words"] == 7
    assert set(metrics["measures"]) == {
        "j",
        "apd",
        "prt",
        "spread_level",
        "spread_change",
        "energy",
        "novelty",
        "sense_shares",
    }
    j = metrics["measures"]["j"]
    assert {"rho", "interval", "leave_one_out", "shuffled", "sample_20"} <= set(j)
    assert j["rho"] > 0.5
    assert metrics["frequency"]["bare_lemma_words"] == [f"word{i}_nn" for i in range(2, 7)]
    assert metrics["frequency"]["words"] == 7


def test_plant_benchmark_changes_writes_the_draws_and_the_stopping_rule(
    benchmark: CatalogConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Four repeats are too few for the pre-registered false-alarm range to be met by chance
    monkeypatch.setattr(planting, "FALSE_ALARM_RANGE", (0.0, 1.0))

    result = planting.plant_benchmark_changes(
        benchmark, SETTINGS, table_path=tmp_path / "t.parquet", metrics_path=tmp_path / "m.json"
    )

    metrics = json.loads((tmp_path / "m.json").read_text())
    assert result.cases == metrics["cases"]["rise"] + metrics["cases"]["replacement"] > 0
    assert metrics["stopping_rule"]["bar"] == 0.9
    assert metrics["stopping_rule"]["rate"] == result.stopping_rate
    assert "0.50" in metrics["detection"]["rise"]
    assert metrics["spread_words"] == 7
    assert result.draws == (result.cases * 2 + 7) * 4


def test_plant_benchmark_changes_stops_on_false_alarms_and_writes_nothing(
    benchmark: CatalogConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(planting, "FALSE_ALARM_RANGE", (0.9, 1.0))

    with pytest.raises(planting.FalseAlarmCheckError):
        planting.plant_benchmark_changes(
            benchmark, SETTINGS, table_path=tmp_path / "t.parquet", metrics_path=tmp_path / "m.json"
        )

    assert not (tmp_path / "m.json").exists()


def test_the_planted_draws_do_not_depend_on_the_number_of_workers(
    benchmark: CatalogConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(planting, "FALSE_ALARM_RANGE", (0.0, 1.0))
    tables = {}
    for workers in (1, 2):
        planting.plant_benchmark_changes(
            benchmark,
            SETTINGS,
            table_path=tmp_path / f"draws_{workers}.parquet",
            metrics_path=tmp_path / f"summary_{workers}.json",
            workers=workers,
        )
        tables[workers] = pl.read_parquet(tmp_path / f"draws_{workers}.parquet")

    assert tables[1].equals(tables[2])
