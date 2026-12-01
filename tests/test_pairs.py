"""Usage-pair measures on synthetic inputs: the distances and DeBERTa's target window. The
encoder's weights are not loaded here."""

from __future__ import annotations

import numpy as np
import pytest

from interpretant.drift.pairs import (
    across_minus_within,
    average_pairwise_distance,
    prototype_distance,
    target_window,
    within_pairwise_distance,
)


def test_pairwise_and_prototype_distances() -> None:
    first = np.array([[1.0, 0.0], [1.0, 0.0]])
    second = np.array([[0.0, 1.0], [1.0, 0.0]])

    assert average_pairwise_distance(first, first) == pytest.approx(0.0)
    assert average_pairwise_distance(first, second) == pytest.approx(0.5)
    assert prototype_distance(first, second) == pytest.approx(1 - np.sqrt(0.5))


def test_within_distance_ignores_each_vector_paired_with_itself() -> None:
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]])

    assert within_pairwise_distance(vectors) == pytest.approx(1.0)


def test_across_minus_within_separates_variety_from_change() -> None:
    rng = np.random.default_rng(1)

    def sample(share_of_second_sense: float) -> np.ndarray:
        senses = np.where(rng.random(400) < share_of_second_sense, 1, 0)
        return np.eye(2)[senses] + rng.normal(0, 0.05, (400, 2))

    varied_early, varied_late = sample(0.5), sample(0.5)
    stable_early, moved_late = sample(0.0), sample(1.0)

    assert average_pairwise_distance(varied_early, varied_late) == pytest.approx(0.5, abs=0.05)
    assert across_minus_within(varied_early, varied_late) == pytest.approx(0.0, abs=0.02)
    assert across_minus_within(stable_early, moved_late) == pytest.approx(1.0, abs=0.02)


def test_the_target_window_covers_the_word_and_centres_long_sequences() -> None:
    offsets = [(i * 5, i * 5 + 4) for i in range(100)]
    assert target_window(offsets[:10], 20, 24, 50) == (0, 10, 4, 5)
    first, last, t_first, t_last = target_window(offsets, 250, 259, 20)
    assert (t_first, t_last) == (50, 52)
    assert last - first == 20 and first <= t_first and t_last <= last
    with pytest.raises(ValueError):
        target_window(offsets, 1000, 1004, 20)
