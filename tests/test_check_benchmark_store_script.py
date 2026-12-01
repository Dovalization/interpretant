"""The check of the benchmarks' store (`scripts/evidence/check_benchmark_store.py`): its parts."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

REPOSITORY = Path(__file__).resolve().parents[1]


def load_script() -> ModuleType:
    """The check script as a module."""
    path = REPOSITORY / "scripts" / "evidence" / "check_benchmark_store.py"
    spec = importlib.util.spec_from_file_location("check_benchmark_store_script", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_benchmark_store_script"] = module
    spec.loader.exec_module(module)
    return module


script = load_script()


def write_uses(root: Path, lemma: str, rows: list[tuple[str, int]]) -> None:
    folder = root / "data" / lemma
    folder.mkdir(parents=True)
    lines = ["lemma\tidentifier\tgrouping\tcontext\tindexes_target_token"]
    lines += [
        f"{lemma}\t{identifier}\t{grouping}\ta {lemma} here\t2:5" for identifier, grouping in rows
    ]
    (folder / "uses.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_the_groupings_keep_the_release_row_order(tmp_path: Path) -> None:
    write_uses(tmp_path, "word", [("c", 2), ("a", 1), ("b", 2)])
    assert script.read_groupings(tmp_path) == {"word": [("c", 2), ("a", 1), ("b", 2)]}


def test_the_periods_take_each_vector_in_row_order() -> None:
    stored = {
        key: np.full(2, value, dtype=np.float32) for key, value in [("a", 1), ("b", 2), ("c", 3)]
    }
    periods = script.split_periods(stored, [("c", 2), ("a", 1), ("b", 2)])
    assert sorted(periods) == [1, 2]
    np.testing.assert_array_equal(periods[1], [[1, 1]])
    np.testing.assert_array_equal(periods[2], [[3, 3], [2, 2]])


@pytest.mark.parametrize(
    ("apd", "j", "met"),
    [(0.864, 0.539, True), (0.873, 0.530, True), (0.875, 0.539, False), (0.864, 0.55, False)],
)
def test_the_bar_holds_apd_and_j_within_the_tolerance(apd: float, j: float, *, met: bool) -> None:
    assert script.meets_bar({"APD": apd, "PRT": 0.0, "J": j}) is met


def test_vectors_count_as_the_same_from_the_cosine_floor() -> None:
    first = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    nearly = np.array([[1.0, 0.001], [0.0, 1.0]], dtype=np.float32)
    apart = np.array([[1.0, 0.1], [0.0, 1.0]], dtype=np.float32)
    identical = script.compare_vectors(first, first)
    assert identical["identical"] == 2 and identical["same"]
    same = script.compare_vectors(first, nearly)
    assert same["same"] and same["identical"] == 1
    assert not script.compare_vectors(first, apart)["same"]


def test_the_sample_is_seeded_sorted_and_capped() -> None:
    groupings = {"b": [("2", 1), ("1", 2)], "a": [("3", 1)]}
    sample = script.sample_usages(groupings, 2, script.SEED)
    assert sample == script.sample_usages(groupings, 2, script.SEED)
    assert sample == sorted(sample) and len(sample) == 2
    assert script.sample_usages(groupings, 10, script.SEED) == [("a", "3"), ("b", "1"), ("b", "2")]


def test_the_agreements_rank_words_by_each_measure() -> None:
    rng = np.random.default_rng(0)
    vectors = {}
    gold = {}
    for rank, word in enumerate(["w1", "w2", "w3", "w4"]):
        early = rng.normal(size=(6, 4)).astype(np.float32) + 5
        late = early + rank * np.array([0, 0, 0, 3], dtype=np.float32)
        vectors[word] = {1: early, 2: late}
        gold[word] = float(rank)
    agreements = script.measure_agreements(vectors, gold)
    assert set(agreements) == {"APD", "PRT", "J"}
    assert agreements["PRT"] == pytest.approx(1.0)
