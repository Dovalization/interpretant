"""The statistics that judge a measure: the shuffle test, the rank test and the intervals.

The rules are the decision agenda's (step 6): a shuffle test relabels the periods and keeps their
sizes, with p = (exceedances + 1) / (shuffles + 1); the rank test sets a value against controls
measured the same way, with p = (1 + controls at or above it) / (controls + 1) (Phipson and Smyth
2010); the BCa interval stops on a degenerate input instead of switching method.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import DegenerateDataWarning, binomtest, bootstrap

from interpretant.detection.contextual import (
    MEASURES,
    PooledUsages,
    compute_split_measures,
)

CONFIDENCE = 0.95


def draw_split_masks(
    early_count: int, total_count: int, count: int, rng: np.random.Generator
) -> NDArray[np.bool_]:
    """``count`` random splits keeping the period sizes; each row marks the early usages."""
    chosen = np.argsort(rng.random((count, total_count)), axis=1)[:, :early_count]
    masks = np.zeros((count, total_count), dtype=bool)
    np.put_along_axis(masks, chosen, values=True, axis=1)
    return masks


def compute_upper_p_value(observed: float, shuffled: NDArray[np.float64]) -> float:
    """The one-sided shuffle p-value of a measure where a larger value means more change."""
    return float((1 + np.count_nonzero(shuffled >= observed)) / (len(shuffled) + 1))


def compute_shuffle_test(
    pooled: PooledUsages,
    early_mask: NDArray[np.bool_],
    *,
    shuffles: int,
    rng: np.random.Generator,
) -> tuple[dict[str, float], dict[str, float]]:
    """Every measure on the given split, and its one-sided shuffle p-value.

    The observed split and its shuffles are scored by the same computation, so a shuffle that
    repeats the observed split ties with it exactly. The sense clusters stay as they are.

    Returns:
        The measures' values and their p-values, each keyed by measure.
    """
    masks = np.vstack(
        [early_mask, draw_split_masks(int(early_mask.sum()), len(early_mask), shuffles, rng)]
    )
    scores = compute_split_measures(pooled, masks)
    values = {name: float(scores[name][0]) for name in MEASURES}
    p_values = {name: compute_upper_p_value(values[name], scores[name][1:]) for name in MEASURES}
    return values, p_values


def compute_rank_p_value(target: float, controls: Sequence[float] | NDArray[np.float64]) -> float:
    """The rank test of a value against controls measured the same way."""
    control_values = np.asarray(controls, dtype=np.float64)
    return float((1 + np.count_nonzero(control_values >= target)) / (len(control_values) + 1))


def compute_bca_interval(
    statistic: Callable[..., Any],
    samples: tuple[NDArray[np.float64], ...],
    *,
    resamples: int,
    seed: int,
) -> tuple[float, float]:
    """The BCa 95% interval of a statistic of paired samples, resampled together.

    Raises:
        scipy.stats.DegenerateDataWarning: as an error, when the resamples are degenerate.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error", DegenerateDataWarning)
        result = bootstrap(
            samples,
            statistic,
            paired=True,
            vectorized=False,
            n_resamples=resamples,
            confidence_level=CONFIDENCE,
            method="BCa",
            random_state=np.random.default_rng(seed),
        )
    interval = result.confidence_interval
    return float(interval.low), float(interval.high)


def compute_wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    """The Wilson score 95% interval of a proportion."""
    interval = binomtest(successes, trials).proportion_ci(
        confidence_level=CONFIDENCE, method="wilson"
    )
    return float(interval.low), float(interval.high)
