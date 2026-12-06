"""The shuffle test, the rank test and the intervals on simulated data (``detection.significance``).

The decision agenda's simulations (step 6: the shuffle floor, J's chance level by n, the rank
rule's false alarms) are kept here as tests.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import DegenerateDataWarning, spearmanr

from interpretant.detection.contextual import build_pooled_usages, compute_j
from interpretant.detection.significance import (
    compute_bca_interval,
    compute_rank_p_value,
    compute_shuffle_test,
    compute_upper_p_value,
    compute_wilson_interval,
    draw_split_masks,
)


def test_upper_and_rank_p_values_count_ties_against_the_value() -> None:
    assert compute_upper_p_value(3.0, np.array([1.0, 2.0, 3.0, 4.0])) == pytest.approx(3 / 5)
    assert compute_rank_p_value(5.0, [1.0, 5.0, 7.0]) == pytest.approx(3 / 4)


def test_draw_split_masks_keeps_the_period_sizes() -> None:
    masks = draw_split_masks(7, 20, 50, np.random.default_rng(1))

    assert masks.shape == (50, 20)
    assert (masks.sum(axis=1) == 7).all()
    assert len({row.tobytes() for row in masks}) > 40


def test_the_shuffle_test_fires_at_about_its_level_when_nothing_changed() -> None:
    rng = np.random.default_rng(2)
    centres = rng.normal(0, 1, (3, 8))
    fired = 0
    draws = 300
    for _ in range(draws):
        senses = rng.choice(3, size=40, p=[0.5, 0.3, 0.2])
        pooled = build_pooled_usages(centres[senses] + rng.normal(0, 0.5, (40, 8)))
        _, p_values = compute_shuffle_test(
            pooled, np.arange(40) < 20, shuffles=199, rng=np.random.default_rng(rng.integers(1e9))
        )
        fired += p_values["j"] <= 0.05

    assert 0.01 <= fired / draws <= 0.10


def test_the_shuffle_test_finds_a_large_change_in_sense_shares() -> None:
    rng = np.random.default_rng(3)
    centres = rng.normal(0, 1, (2, 8))
    early = centres[rng.choice(2, size=30, p=[0.9, 0.1])] + rng.normal(0, 0.3, (30, 8))
    late = centres[rng.choice(2, size=30, p=[0.1, 0.9])] + rng.normal(0, 0.3, (30, 8))

    values, p_values = compute_shuffle_test(
        build_pooled_usages(np.vstack([early, late])),
        np.arange(60) < 30,
        shuffles=199,
        rng=np.random.default_rng(4),
    )

    assert p_values["j"] == pytest.approx(1 / 200)
    assert values["j"] == pytest.approx(compute_j(early, late))


def test_j_chance_level_falls_with_the_number_of_usages() -> None:
    rng = np.random.default_rng(5)

    def chance_level(count: int) -> float:
        values = [
            compute_j(rng.normal(0, 1, (count, 8)) + 1, rng.normal(0, 1, (count, 8)) + 1)
            for _ in range(200)
        ]
        return float(np.quantile(values, 0.95))

    assert chance_level(80) < chance_level(20) / 2


def test_the_rank_rule_flags_a_stable_target_at_about_its_level() -> None:
    rng = np.random.default_rng(6)
    trials = 4000
    flagged = sum(
        compute_rank_p_value(rng.normal(), rng.normal(size=40)) <= 0.05 for _ in range(trials)
    )

    assert 0.035 <= flagged / trials <= 0.065


def test_the_bca_interval_holds_the_correlation_of_paired_samples() -> None:
    rng = np.random.default_rng(7)
    first = rng.normal(size=60)
    second = first + rng.normal(0, 0.7, size=60)

    def correlation(x: np.ndarray, y: np.ndarray) -> float:
        return float(spearmanr(x, y).statistic)

    low, high = compute_bca_interval(correlation, (first, second), resamples=2000, seed=8)

    assert low < correlation(first, second) < high
    assert low > 0.3 and high < 1


def test_the_bca_interval_stops_on_degenerate_resamples() -> None:
    def mean(x: np.ndarray) -> float:
        return float(np.mean(x))

    with pytest.raises(DegenerateDataWarning):
        compute_bca_interval(mean, (np.ones(20),), resamples=200, seed=9)


def test_the_wilson_interval_of_half() -> None:
    low, high = compute_wilson_interval(5, 10)

    assert (low, high) == pytest.approx((0.2366, 0.7634), abs=1e-4)
