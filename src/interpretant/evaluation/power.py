"""The planted draws scored by every measure, and how often each detects them (step I3, part 2).

Each draw gets every measure and its one-sided shuffle test (``detection.significance``). A draw
is detected at the given level. Beside the shuffle test, the rank test sets a draw's J against the
J at share 0 of the other words' rises at the same repeat, the form step I7 will use.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from interpretant.detection.contextual import MEASURES, build_pooled_usages, normalise_rows
from interpretant.detection.significance import (
    compute_rank_p_value,
    compute_shuffle_test,
    compute_wilson_interval,
)
from interpretant.evaluation.planted import (
    PlantedCase,
    PlantedSpec,
    SensePool,
    add_isotropic_noise,
    draw_planted_periods,
    plan_periods,
    plan_unplanted_periods,
)
from interpretant.evaluation.seeds import build_seed

SPREAD_DESIGN = "spread"
UNSPLIT = "unsplit"
P_VALUE_SUFFIX = "_p"


def run_planted_case(
    case: PlantedCase,
    pool: SensePool,
    vectors: Mapping[str, NDArray[np.float32]],
    spec: PlantedSpec,
    half: str = UNSPLIT,
) -> pl.DataFrame:
    """Every share's draws of one planted case, each with every measure and its p-value.

    A draw's random stream comes from the step's seed, the case, the share and the repeat.
    """
    rows = []
    planted_clusters = (case.rising, *case.falling)
    for share in spec.shares:
        plans = plan_periods(pool, case, share, spec.usages_per_period)
        for repeat in range(spec.repeats):
            rng = np.random.default_rng(build_seed(spec.seed, case.name, f"{share:.2f}", repeat))
            early, late = draw_planted_periods(pool, plans, planted_clusters, rng)
            scores = _score_draw(_stack(vectors, early), _stack(vectors, late), spec.shuffles, rng)
            rows.append(
                {
                    "case": case.name,
                    "word": case.word,
                    "design": case.design,
                    "half": half,
                    "share": share,
                    "repeat": repeat,
                    **scores,
                }
            )
    return pl.DataFrame(rows)


def run_spread_case(
    pool: SensePool,
    vectors: Mapping[str, NDArray[np.float32]],
    spread_rise: float,
    noise_scale: float,
    spec: PlantedSpec,
) -> pl.DataFrame:
    """The spread-only draws of one word at one grade: B's unit vectors get isotropic noise.

    Both periods are drawn as at share 0, and both are normalised to unit vectors before they are
    measured. The row's ``share`` holds the spread rise.
    """
    rows = []
    plans = plan_unplanted_periods(pool, spec.usages_per_period)
    case = f"{pool.word}/{SPREAD_DESIGN}/{spread_rise:.2f}"
    for repeat in range(spec.repeats):
        rng = np.random.default_rng(build_seed(spec.seed, case, repeat))
        early, late = draw_planted_periods(pool, plans, (), rng)
        early_vectors = normalise_rows(_stack(vectors, early))
        late_vectors = add_isotropic_noise(_stack(vectors, late), noise_scale, rng)
        scores = _score_draw(early_vectors, late_vectors, spec.shuffles, rng)
        rows.append(
            {
                "case": case,
                "word": pool.word,
                "design": SPREAD_DESIGN,
                "half": UNSPLIT,
                "share": spread_rise,
                "repeat": repeat,
                **scores,
            }
        )
    return pl.DataFrame(rows)


def add_rank_p_values(draws: pl.DataFrame) -> pl.DataFrame:
    """Each draw's rank p-value of J against the share-0 rises of the other words, same repeat."""
    controls = draws.filter((pl.col("design") == "rise") & (pl.col("share") == 0.0))
    by_repeat: dict[int, list[tuple[str, float]]] = {}
    for word, repeat, value in controls.select("word", "repeat", "j").iter_rows():
        by_repeat.setdefault(repeat, []).append((word, value))
    p_values = [
        compute_rank_p_value(
            value, [control for other, control in by_repeat.get(repeat, []) if other != word]
        )
        for word, repeat, value in draws.select("word", "repeat", "j").iter_rows()
    ]
    return draws.with_columns(pl.Series("j_rank_p", p_values, dtype=pl.Float64))


def summarise_detection(
    draws: pl.DataFrame, level: float, measures: Sequence[str] = MEASURES
) -> dict[str, Any]:
    """Each measure's detection rate with its Wilson interval, by design and share.

    Rates are given over all of a design's draws and within each relatedness half.
    """
    summary: dict[str, Any] = {}
    for (design, share), group in _groups(draws):
        halves = {"all": group} | {
            half: group.filter(pl.col("half") == half)
            for half in sorted(set(group["half"].to_list()) - {UNSPLIT})
        }
        summary.setdefault(design, {})[f"{share:.2f}"] = {
            half: {
                measure: summarise_rate(rows[f"{measure}{P_VALUE_SUFFIX}"], level)
                for measure in measures
            }
            for half, rows in halves.items()
            if len(rows)
        }
    return summary


def summarise_rank_detection(draws: pl.DataFrame, level: float) -> dict[str, Any]:
    """The rank test's detection rate of J with its Wilson interval, by design and share."""
    summary: dict[str, Any] = {}
    for (design, share), group in _groups(draws):
        summary.setdefault(design, {})[f"{share:.2f}"] = summarise_rate(group["j_rank_p"], level)
    return summary


def summarise_means(draws: pl.DataFrame, measures: Sequence[str] = MEASURES) -> dict[str, Any]:
    """Each measure's mean by design and share."""
    summary: dict[str, Any] = {}
    for (design, share), group in _groups(draws):
        summary.setdefault(design, {})[f"{share:.2f}"] = {
            measure: float(np.mean(group[measure].to_numpy())) for measure in measures
        }
    return summary


def summarise_case_means(draws: pl.DataFrame, measure: str = "j") -> dict[str, dict[str, float]]:
    """One measure's mean for each case at each share."""
    summary: dict[str, dict[str, float]] = {}
    means = draws.group_by("case", "share").agg(pl.col(measure).mean()).sort("case", "share")
    for case, share, mean in means.iter_rows():
        summary.setdefault(case, {})[f"{share:.2f}"] = float(mean)
    return summary


def summarise_rate(p_values: pl.Series, level: float) -> dict[str, Any]:
    """The share of p-values at or under the level, with its Wilson interval and the draws."""
    detected = int((p_values <= level).sum())
    low, high = compute_wilson_interval(detected, len(p_values))
    return {"rate": detected / len(p_values), "interval": [low, high], "draws": len(p_values)}


def _score_draw(
    early: NDArray[np.floating[Any]],
    late: NDArray[np.floating[Any]],
    shuffles: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    pooled = build_pooled_usages(np.vstack([early, late]))
    mask = np.arange(len(early) + len(late)) < len(early)
    values, p_values = compute_shuffle_test(pooled, mask, shuffles=shuffles, rng=rng)
    return values | {f"{name}{P_VALUE_SUFFIX}": p_value for name, p_value in p_values.items()}


def _stack(
    vectors: Mapping[str, NDArray[np.float32]], identifiers: Sequence[str]
) -> NDArray[np.float32]:
    return np.vstack([vectors[identifier] for identifier in identifiers])


def _groups(draws: pl.DataFrame) -> list[tuple[tuple[str, float], pl.DataFrame]]:
    keys = draws.select("design", "share").unique().sort("design", "share").iter_rows()
    return [
        ((design, share), draws.filter((pl.col("design") == design) & (pl.col("share") == share)))
        for design, share in keys
    ]
