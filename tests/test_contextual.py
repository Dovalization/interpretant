"""The change measures on synthetic vectors (``detection.contextual``)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.distance import jensenshannon

from interpretant.detection.contextual import (
    MEASURES,
    build_pooled_usages,
    cluster_senses,
    compute_apd,
    compute_j,
    compute_prt,
    compute_split_measures,
    compute_spread,
)


def draw_senses(
    rng: np.random.Generator, shares: list[float], count: int, centres: np.ndarray
) -> np.ndarray:
    senses = rng.choice(len(shares), size=count, p=shares)
    return centres[senses] + rng.normal(0, 0.15, (count, centres.shape[1]))


def sense_centres(rng: np.random.Generator, senses: int = 3, dimensions: int = 16) -> np.ndarray:
    return rng.normal(0, 1, (senses, dimensions))


def test_pairwise_and_prototype_distances() -> None:
    first = np.array([[1.0, 0.0], [1.0, 0.0]])
    second = np.array([[0.0, 1.0], [1.0, 0.0]])

    assert compute_apd(first, first) == pytest.approx(0.0)
    assert compute_apd(first, second) == pytest.approx(0.5)
    assert compute_prt(first, second) == pytest.approx(1 - np.sqrt(0.5))


def test_compute_spread_ignores_each_vector_paired_with_itself() -> None:
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]])

    assert compute_spread(vectors) == pytest.approx(1.0)


def test_compute_j_separates_variety_from_change() -> None:
    rng = np.random.default_rng(1)

    def sample(share_of_second_sense: float) -> np.ndarray:
        senses = np.where(rng.random(400) < share_of_second_sense, 1, 0)
        return np.eye(2)[senses] + rng.normal(0, 0.05, (400, 2))

    varied_early, varied_late = sample(0.5), sample(0.5)
    stable_early, moved_late = sample(0.0), sample(1.0)

    assert compute_apd(varied_early, varied_late) == pytest.approx(0.5, abs=0.05)
    assert compute_j(varied_early, varied_late) == pytest.approx(0.0, abs=0.02)
    assert compute_j(stable_early, moved_late) == pytest.approx(1.0, abs=0.02)


def test_split_measures_agree_with_the_pairwise_functions() -> None:
    rng = np.random.default_rng(2)
    centres = sense_centres(rng)
    early = draw_senses(rng, [0.6, 0.3, 0.1], 30, centres).astype(np.float32)
    late = draw_senses(rng, [0.2, 0.3, 0.5], 40, centres).astype(np.float32)
    pooled = build_pooled_usages(np.vstack([early, late]))
    mask = np.r_[np.ones(30, dtype=bool), np.zeros(40, dtype=bool)]

    scores = compute_split_measures(pooled, mask)

    assert scores["apd"][0] == pytest.approx(compute_apd(early, late), abs=1e-9)
    assert scores["j"][0] == pytest.approx(compute_j(early, late), abs=1e-7)
    assert scores["prt"][0] == pytest.approx(compute_prt(early, late), abs=1e-9)
    assert scores["spread_change"][0] == pytest.approx(
        compute_spread(late) - compute_spread(early), abs=1e-9
    )
    assert set(scores) == set(MEASURES)


def test_energy_distance_matches_its_definition_over_distinct_pairs() -> None:
    rng = np.random.default_rng(3)
    vectors = rng.normal(0, 1, (24, 8))
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    early, late = unit[:10], unit[10:]

    def mean_distance(first: np.ndarray, second: np.ndarray, *, distinct: bool) -> float:
        distances = np.linalg.norm(first[:, None] - second[None], axis=2)
        if distinct:
            return float(distances.sum() / (len(first) * (len(first) - 1)))
        return float(distances.mean())

    expected = (
        2 * mean_distance(early, late, distinct=False)
        - mean_distance(early, early, distinct=True)
        - mean_distance(late, late, distinct=True)
    )
    pooled = build_pooled_usages(vectors)

    scores = compute_split_measures(pooled, np.arange(24) < 10)

    assert scores["energy"][0] == pytest.approx(expected, abs=1e-9)


def test_novelty_rises_when_the_late_period_brings_a_sense_the_early_one_lacks() -> None:
    rng = np.random.default_rng(4)
    centres = sense_centres(rng)
    early = draw_senses(rng, [0.5, 0.5, 0.0], 40, centres)
    same = draw_senses(rng, [0.5, 0.5, 0.0], 40, centres)
    arriving = draw_senses(rng, [0.3, 0.3, 0.4], 40, centres)
    mask = np.arange(80) < 40

    stable = compute_split_measures(build_pooled_usages(np.vstack([early, same])), mask)
    changed = compute_split_measures(build_pooled_usages(np.vstack([early, arriving])), mask)

    assert changed["novelty"][0] > stable["novelty"][0] + 0.1
    assert abs(stable["novelty"][0]) < 0.1


def test_cluster_senses_finds_well_separated_senses() -> None:
    rng = np.random.default_rng(5)
    centres = np.eye(16)[:3] * 4
    vectors = draw_senses(rng, [1 / 3, 1 / 3, 1 / 3], 60, centres)
    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    labels = cluster_senses(unit @ unit.T)

    assert len(set(labels.tolist())) == 3


def test_sense_shares_divergence_is_the_jensen_shannon_divergence_of_cluster_shares() -> None:
    rng = np.random.default_rng(6)
    centres = np.eye(16)[:2] * 4
    early = draw_senses(rng, [1.0, 0.0], 30, centres)
    late = draw_senses(rng, [0.5, 0.5], 30, centres)
    pooled = build_pooled_usages(np.vstack([early, late]))

    scores = compute_split_measures(pooled, np.arange(60) < 30)

    cluster_count = pooled.sense_labels.max() + 1
    early_shares = np.bincount(pooled.sense_labels[:30], minlength=cluster_count) / 30
    late_shares = np.bincount(pooled.sense_labels[30:], minlength=cluster_count) / 30
    expected = jensenshannon(early_shares, late_shares, base=2) ** 2
    assert scores["sense_shares"][0] == pytest.approx(expected, abs=1e-9)
    assert scores["sense_shares"][0] > 0.2


def test_split_measures_refuse_a_period_of_one_usage() -> None:
    rng = np.random.default_rng(7)
    pooled = build_pooled_usages(rng.normal(0, 1, (12, 4)))

    with pytest.raises(ValueError, match="two usages"):
        compute_split_measures(pooled, np.arange(12) < 1)
