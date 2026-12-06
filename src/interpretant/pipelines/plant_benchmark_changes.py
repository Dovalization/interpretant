"""Step I3, part 2: changes planted from DWUG EN 3.0.0's sense clusters (pre-registration 3).

Every eligible rise and replacement is drawn at each share, and every word's spread-only case at
each grade, each draw scored by every measure and its shuffle test (``evaluation.power``). The
code check comes first: with nothing planted, J's shuffle test must fire in 3% to 7% of the rises'
draws, or the run stops and writes nothing. The stopping rule, J detecting the rises at the
largest share in at least 90% of draws, is the step's bar and is reported, not raised
(``docs/benchmark_measures.md``).
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from threadpoolctl import threadpool_limits

from interpretant.catalog.benchmark_tables import save_benchmark_outputs
from interpretant.catalog.config import CatalogConfig
from interpretant.detection.contextual import normalise_rows
from interpretant.evaluation.benchmarks import (
    read_dwug_clusters,
    read_dwug_groupings,
    read_dwug_judgments,
)
from interpretant.evaluation.planted import (
    InfeasibleDrawError,
    PlantedCase,
    PlantedSpec,
    SensePool,
    build_sense_pool,
    compute_relatedness,
    find_eligible_cases,
    find_noise_scale,
    plan_unplanted_periods,
    split_by_relatedness,
)
from interpretant.evaluation.power import (
    SPREAD_DESIGN,
    UNSPLIT,
    add_rank_p_values,
    run_planted_case,
    run_spread_case,
    summarise_case_means,
    summarise_detection,
    summarise_means,
    summarise_rank_detection,
    summarise_rate,
)
from interpretant.evaluation.seeds import build_seed
from interpretant.pipelines.benchmark_inputs import find_dwug_root, load_dwug_vectors
from interpretant.pipelines.params import BenchmarkMeasuresSettings
from interpretant.pipelines.progress import SILENT, Progress

# Pre-registered (docs/benchmark_measures.md, part 2): the code check's range for J's false alarms
# with nothing planted, the stopping rule's detection rate at the largest share, and the judged
# pairs a case needs to enter the relatedness split
FALSE_ALARM_RANGE = (0.03, 0.07)
STOPPING_DETECTION = 0.90
MINIMUM_JUDGED_PAIRS = 10


class FalseAlarmCheckError(RuntimeError):
    """With nothing planted, J's shuffle test fires outside its pre-registered range."""


@dataclass(frozen=True)
class PlantedChangesResult:
    """The cases and draws scored, J's false alarms and the stopping rule's rate and verdict."""

    cases: int
    draws: int
    false_alarm_rate: float
    stopping_rate: float
    passed: bool


def plant_benchmark_changes(
    catalog: CatalogConfig,
    settings: BenchmarkMeasuresSettings,
    *,
    table_path: Path,
    metrics_path: Path,
    workers: int = 1,
    progress: Progress = SILENT,
) -> PlantedChangesResult:
    """Draw and score every planted case and spread-only case, then write the table and summary.

    The cases are drawn by ``workers`` processes, each on one thread: on many small matrices that
    is several times faster than the numerical libraries' thread pools. Every draw has its own
    seed, so the number of workers changes no result.

    Raises:
        FalseAlarmCheckError: if J's false alarms with nothing planted fall outside 3% to 7%.
        ReleaseMismatchError: if 3.0.0's usages are not 2.0.1's.
    """
    with threadpool_limits(limits=1):
        return _plant_benchmark_changes(
            catalog,
            settings,
            table_path=table_path,
            metrics_path=metrics_path,
            workers=workers,
            progress=progress,
        )


def _plant_benchmark_changes(
    catalog: CatalogConfig,
    settings: BenchmarkMeasuresSettings,
    *,
    table_path: Path,
    metrics_path: Path,
    workers: int,
    progress: Progress,
) -> PlantedChangesResult:
    progress.stage("reading DWUG EN")
    vectors = load_dwug_vectors(catalog)
    root = find_dwug_root(catalog.dwug_en_3.path)
    clusters, groupings = read_dwug_clusters(root), read_dwug_groupings(root)
    judgments = read_dwug_judgments(root)
    pools = {
        word: build_sense_pool(word, clusters[word], groupings[word]) for word in sorted(clusters)
    }
    spec = PlantedSpec(
        usages_per_period=settings.planted_usages,
        shares=tuple(settings.planted_shares),
        repeats=settings.repeats,
        shuffles=settings.shuffles,
        seed=settings.seed,
    )
    cases = find_eligible_cases(pools, spec.usages_per_period, max(spec.shares))
    relatedness = {
        case.name: compute_relatedness(case, pools[case.word], judgments.get(case.word, {}))
        for case in cases
    }
    halves = _split_designs(cases, relatedness)

    progress.stage("noise scales")
    spread_words, noise_scales = _noise_scales(pools, vectors, settings, spec)

    total = len(cases) * len(spec.shares) * spec.repeats
    total += len(spread_words) * len(settings.spread_rises) * spec.repeats
    progress.stage("planted draws", total=total)
    tasks: list[tuple[Callable[..., pl.DataFrame], tuple[Any, ...], int]] = [
        (
            _draw_planted_case,
            (case, pools[case.word], vectors[case.word], spec, halves.get(case.name, UNSPLIT)),
            len(spec.shares) * spec.repeats,
        )
        for case in cases
    ] + [
        (
            _draw_spread_case,
            (pools[word], vectors[word], rise, noise_scales[word][f"{rise:.2f}"], spec),
            spec.repeats,
        )
        for word in spread_words
        for rise in settings.spread_rises
    ]
    draws = add_rank_p_values(pl.concat(_run_tasks(tasks, workers, progress)))

    false_alarms = summarise_rate(_rise_p_values(draws, 0.0), settings.level)
    if not FALSE_ALARM_RANGE[0] <= false_alarms["rate"] <= FALSE_ALARM_RANGE[1]:
        raise FalseAlarmCheckError(
            f"with nothing planted J fires in {false_alarms['rate']:.3f} of the rises' draws, "
            f"outside {FALSE_ALARM_RANGE}"
        )
    stopping = summarise_rate(_rise_p_values(draws, max(spec.shares)), settings.level)
    planted = draws.filter(pl.col("design") != SPREAD_DESIGN)
    metrics: dict[str, Any] = {
        "cases": {
            design: sum(case.design == design for case in cases)
            for design in ("rise", "replacement")
        },
        "case_words": {
            design: len({case.word for case in cases if case.design == design})
            for design in ("rise", "replacement")
        },
        "relatedness": {
            name: {
                "mean": mean if pairs else None,
                "pairs": pairs,
                "half": halves.get(name, UNSPLIT),
            }
            for name, (mean, pairs) in relatedness.items()
        },
        "spread_words": len(spread_words),
        "spread_skipped": sorted(set(pools) - set(spread_words)),
        "noise_scales": noise_scales,
        "false_alarm_check": false_alarms | {"range": list(FALSE_ALARM_RANGE), "passed": True},
        "stopping_rule": stopping
        | {"bar": STOPPING_DETECTION, "passed": stopping["rate"] >= STOPPING_DETECTION},
        "detection": summarise_detection(draws, settings.level),
        "rank_detection": summarise_rank_detection(planted, settings.level),
        "means": summarise_means(draws),
        "j_means_by_case": summarise_case_means(planted),
    }
    save_benchmark_outputs(draws, metrics, table_path=table_path, metrics_path=metrics_path)
    return PlantedChangesResult(
        cases=len(cases),
        draws=draws.height,
        false_alarm_rate=false_alarms["rate"],
        stopping_rate=stopping["rate"],
        passed=stopping["rate"] >= STOPPING_DETECTION,
    )


def _split_designs(
    cases: list[PlantedCase], relatedness: Mapping[str, tuple[float, int]]
) -> dict[str, str]:
    """Each case's relatedness half, split at the median within its own design."""
    halves: dict[str, str] = {}
    for design in ("rise", "replacement"):
        names = {case.name for case in cases if case.design == design}
        halves |= split_by_relatedness(
            {name: value for name, value in relatedness.items() if name in names},
            MINIMUM_JUDGED_PAIRS,
        )
    return halves


def _noise_scales(
    pools: Mapping[str, SensePool],
    vectors: Mapping[str, Mapping[str, NDArray[np.float32]]],
    settings: BenchmarkMeasuresSettings,
    spec: PlantedSpec,
) -> tuple[list[str], dict[str, dict[str, float]]]:
    """The words whose spread-only draws are possible, and each one's noise scale by grade."""
    words, scales = [], {}
    for word, pool in pools.items():
        try:
            plan_unplanted_periods(pool, spec.usages_per_period)
        except InfeasibleDrawError:
            continue
        identifiers = sorted(pool.members(list(pool.identifiers)))
        unit = normalise_rows(np.vstack([vectors[word][identifier] for identifier in identifiers]))
        scales[word] = {
            f"{rise:.2f}": find_noise_scale(
                unit,
                rise,
                np.random.default_rng(build_seed(settings.seed, "noise scale", word, rise)),
            )
            for rise in settings.spread_rises
        }
        words.append(word)
    return words, scales


def _rise_p_values(draws: pl.DataFrame, share: float) -> pl.Series:
    """J's shuffle p-values over the rises' draws at one share."""
    return draws.filter((pl.col("design") == "rise") & (pl.col("share") == share))["j_p"]


def _run_tasks(
    tasks: list[tuple[Callable[..., pl.DataFrame], tuple[Any, ...], int]],
    workers: int,
    progress: Progress,
) -> list[pl.DataFrame]:
    """Each task's table, in the tasks' order, run here or by a pool of spawned processes."""
    if workers == 1:
        tables = []
        for function, arguments, draws in tasks:
            tables.append(function(*arguments))
            progress.advance(draws)
        return tables
    results: dict[int, pl.DataFrame] = {}
    # Spawned, not forked: a fork would inherit the parent's numerical thread pools
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
        futures = {
            executor.submit(function, *arguments): (index, draws)
            for index, (function, arguments, draws) in enumerate(tasks)
        }
        for future in as_completed(futures):
            index, draws = futures[future]
            results[index] = future.result()
            progress.advance(draws)
    return [results[index] for index in range(len(tasks))]


def _draw_planted_case(
    case: PlantedCase,
    pool: SensePool,
    vectors: Mapping[str, NDArray[np.float32]],
    spec: PlantedSpec,
    half: str,
) -> pl.DataFrame:
    with threadpool_limits(limits=1):
        return run_planted_case(case, pool, vectors, spec, half)


def _draw_spread_case(
    pool: SensePool,
    vectors: Mapping[str, NDArray[np.float32]],
    spread_rise: float,
    noise_scale: float,
    spec: PlantedSpec,
) -> pl.DataFrame:
    with threadpool_limits(limits=1):
        return run_spread_case(pool, vectors, spread_rise, noise_scale, spec)
