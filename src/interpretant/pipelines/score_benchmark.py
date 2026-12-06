"""Step I3, part 1: the measures against DWUG EN 3.0.0's graded change (pre-registration 2).

Each measure is computed for the 46 words on their two periods and set against the graded change
with a BCa interval and a leave-one-out range, then with the periods shuffled and on samples of
50 and 100 usages a period; a frequency baseline comes from SemEval-2020's English corpus
(``docs/benchmark_measures.md``). The code check runs first: on 2.0.1's graded change, J, APD and
PRT must reproduce round U's agreement, or the run stops before any number of 3.0.0 exists.
"""

from __future__ import annotations

import gzip
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from interpretant.catalog.benchmark_tables import save_benchmark_outputs
from interpretant.catalog.config import CatalogConfig
from interpretant.detection.contextual import MEASURES
from interpretant.evaluation.agreement import (
    build_agreement_values,
    compute_agreement,
    compute_frequency_changes,
    compute_sample_agreements,
    compute_shuffled_agreements,
    compute_word_measures,
    count_tokens,
    find_frequency_token,
    summarise_rhos,
)
from interpretant.evaluation.benchmarks import dwug_graded_change, read_dwug_groupings
from interpretant.evaluation.seeds import build_seed
from interpretant.pipelines.benchmark_inputs import find_dwug_root, load_dwug_vectors, stack_periods
from interpretant.pipelines.params import BenchmarkMeasuresSettings
from interpretant.pipelines.progress import SILENT, Progress

# Pre-registered (docs/benchmark_measures.md, part 1): round U's agreements on 2.0.1 and the
# distance within which the new code must reproduce them
ROUND_U = {"j": 0.539, "apd": 0.864, "prt": 0.650}
ROUND_U_TOLERANCE = 0.001
FREQUENCY = "frequency"
# SemEval-2020's English lemma corpora, inside its release
_SEMEVAL_CORPORA = ("corpus1/lemma/ccoha1.txt.gz", "corpus2/lemma/ccoha2.txt.gz")


class RoundUCheckError(RuntimeError):
    """The measures do not reproduce round U's agreement on DWUG EN 2.0.1."""


@dataclass(frozen=True)
class ScoreBenchmarkResult:
    """The words scored, the code check's agreements and each measure's full-sample rho."""

    words: int
    round_u: dict[str, float]
    rhos: dict[str, float]


def score_benchmark(
    catalog: CatalogConfig,
    settings: BenchmarkMeasuresSettings,
    *,
    table_path: Path,
    metrics_path: Path,
    progress: Progress = SILENT,
) -> ScoreBenchmarkResult:
    """Score every measure against the graded change and write the table and its summary.

    The numerical libraries run on one thread: on many small matrices that is several times
    faster than their thread pools, which contend for the cores.

    Raises:
        RoundUCheckError: if J, APD or PRT miss round U's agreement on 2.0.1 by more than 0.001.
        ReleaseMismatchError: if 3.0.0's usages are not 2.0.1's.
    """
    with threadpool_limits(limits=1):
        return _score_benchmark(
            catalog, settings, table_path=table_path, metrics_path=metrics_path, progress=progress
        )


def _score_benchmark(
    catalog: CatalogConfig,
    settings: BenchmarkMeasuresSettings,
    *,
    table_path: Path,
    metrics_path: Path,
    progress: Progress,
) -> ScoreBenchmarkResult:
    progress.stage("reading DWUG EN")
    vectors = load_dwug_vectors(catalog)
    root = find_dwug_root(catalog.dwug_en_3.path)
    groupings = read_dwug_groupings(root)
    periods = {word: stack_periods(vectors[word], groupings[word]) for word in sorted(vectors)}

    progress.stage("measuring every word")
    measures = compute_word_measures(periods)
    round_u = _check_round_u(measures, dwug_graded_change(find_dwug_root(catalog.dwug_en.path)))
    gold = dwug_graded_change(root)

    progress.stage("frequency baseline")
    frequencies, bare_lemma_words = _frequency_changes(catalog.semeval_en.path, sorted(periods))

    progress.stage("agreements and intervals")
    values_by_measure = build_agreement_values(measures) | {FREQUENCY: frequencies}
    agreements = {
        name: compute_agreement(
            values,
            gold,
            resamples=settings.bootstrap_resamples,
            seed=build_seed(settings.seed, "interval", name),
        )
        for name, values in values_by_measure.items()
    }

    progress.stage("shuffled periods")
    shuffled = compute_shuffled_agreements(
        periods, gold, shuffles=settings.repeats, seed=settings.seed
    )
    progress.stage("small samples")
    sampled = {
        size: compute_sample_agreements(
            periods, gold, size=size, repeats=settings.repeats, seed=settings.seed
        )
        for size in settings.sample_sizes
    }

    metrics: dict[str, Any] = {
        "words": len(periods),
        "round_u_check": round_u | {"tolerance": ROUND_U_TOLERANCE, "passed": True},
        "measures": {
            name: {
                "rho": agreements[name].rho,
                "interval": list(agreements[name].interval),
                "leave_one_out": list(agreements[name].leave_one_out),
                "shuffled": summarise_rhos(shuffled[name])
                | {"share_kept": summarise_rhos(shuffled[name])["median"] / agreements[name].rho},
            }
            | {f"sample_{size}": summarise_rhos(sampled[size][name]) for size in sampled}
            for name in MEASURES
        },
        FREQUENCY: {
            "rho": agreements[FREQUENCY].rho,
            "interval": list(agreements[FREQUENCY].interval),
            "leave_one_out": list(agreements[FREQUENCY].leave_one_out),
            "words": agreements[FREQUENCY].words,
            "bare_lemma_words": bare_lemma_words,
            "uncounted_words": sorted(set(periods) - set(frequencies)),
        },
    }
    table = pl.DataFrame(
        [
            {
                "word": word,
                "graded_change": gold.get(word),
                FREQUENCY: frequencies.get(word),
                "early_usages": len(periods[word][0]),
                "late_usages": len(periods[word][1]),
                **measures[word],
            }
            for word in sorted(periods)
        ]
    )
    save_benchmark_outputs(table, metrics, table_path=table_path, metrics_path=metrics_path)
    return ScoreBenchmarkResult(
        words=len(periods),
        round_u=round_u,
        rhos={name: agreement.rho for name, agreement in agreements.items()},
    )


def _check_round_u(
    measures: dict[str, dict[str, float]], gold: dict[str, float]
) -> dict[str, float]:
    words = sorted(set(measures) & set(gold))
    agreements = {
        name: float(
            spearmanr(
                [measures[word][name] for word in words], [gold[word] for word in words]
            ).statistic
        )
        for name in ROUND_U
    }
    missed = {
        name: value
        for name, value in agreements.items()
        if abs(value - ROUND_U[name]) > ROUND_U_TOLERANCE
    }
    if missed:
        raise RoundUCheckError(f"round U's agreements are {ROUND_U}; the measures give {missed}")
    return agreements


def _frequency_changes(release: Path, words: list[str]) -> tuple[dict[str, float], list[str]]:
    """Each word's frequency change between the corpora, and the words counted by bare lemma."""
    targets = set((release / "targets.txt").read_text(encoding="utf-8").split())
    tokens = {word: find_frequency_token(word, targets) for word in words}
    first, second = (
        count_tokens(_read_lines(release / corpus), set(tokens.values()))
        for corpus in _SEMEVAL_CORPORA
    )
    bare_lemma_words = sorted(word for word in words if word not in targets)
    return compute_frequency_changes(tokens, first, second), bare_lemma_words


def _read_lines(path: Path) -> Iterator[str]:
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        yield from lines
