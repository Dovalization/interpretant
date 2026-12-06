"""The measures' agreement with graded change on synthetic words (``evaluation.agreement``)."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from interpretant.detection.contextual import compute_j, compute_prt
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


def synthetic_words(count: int = 14, usages: int = 40):
    """Words whose late period moves a growing share of usages to a second sense."""
    rng = np.random.default_rng(1)
    periods, gold = {}, {}
    for index in range(count):
        centres = rng.normal(0, 1, (2, 10))
        share = index / (count - 1)
        late_senses = (rng.random(usages) < share).astype(int)
        early = centres[0] + rng.normal(0, 0.5, (usages, 10))
        late = centres[late_senses] + rng.normal(0, 0.5, (usages, 10))
        periods[f"word{index}"] = (early, late)
        gold[f"word{index}"] = share + rng.normal(0, 0.05)
    return periods, gold


def test_compute_word_measures_matches_the_pairwise_functions() -> None:
    periods, _ = synthetic_words(count=3)

    measures = compute_word_measures(periods)

    early, late = periods["word2"]
    assert measures["word2"]["j"] == pytest.approx(compute_j(early, late), abs=1e-7)
    assert measures["word2"]["prt"] == pytest.approx(compute_prt(early, late), abs=1e-9)


def test_compute_agreement_gives_rho_with_an_interval_and_a_range() -> None:
    periods, gold = synthetic_words()
    values = {word: measures["j"] for word, measures in compute_word_measures(periods).items()}

    agreement = compute_agreement(values, gold, resamples=500, seed=2)

    assert agreement.rho > 0.8
    assert agreement.interval[0] < agreement.rho < agreement.interval[1]
    assert agreement.leave_one_out[0] <= agreement.rho <= agreement.leave_one_out[1]
    assert agreement.words == 14


def test_shuffled_periods_take_j_agreement_to_chance() -> None:
    periods, gold = synthetic_words()

    shuffled = compute_shuffled_agreements(periods, gold, shuffles=30, seed=3)

    assert shuffled["j"].shape == (30,)
    assert abs(summarise_rhos(shuffled["j"])["median"]) < 0.35


def test_small_samples_keep_most_of_the_agreement() -> None:
    periods, gold = synthetic_words()

    sampled = compute_sample_agreements(periods, gold, size=20, repeats=5, seed=4)

    assert sampled["j"].shape == (5,)
    assert summarise_rhos(sampled["j"])["median"] > 0.6


def test_frequency_tokens_counts_and_changes() -> None:
    assert find_frequency_token("attack_nn", {"attack_nn"}) == "attack_nn"
    assert find_frequency_token("bit_nn", {"attack_nn"}) == "bit"

    counts, total = count_tokens(["the attack_nn came", "a bit of attack_nn"], {"attack_nn", "bit"})
    assert counts == Counter({"attack_nn": 2, "bit": 1}) and total == 7

    changes = compute_frequency_changes(
        {"attack_nn": "attack_nn", "bit_nn": "bit", "gone_nn": "gone"},
        (Counter({"attack_nn": 10, "bit": 5}), 1_000_000),
        (Counter({"attack_nn": 40, "bit": 5}), 2_000_000),
    )
    assert changes["attack_nn"] == pytest.approx(np.log(2))
    assert changes["bit_nn"] == pytest.approx(np.log(2))
    assert "gone_nn" not in changes


def test_spread_change_meets_graded_change_by_its_size() -> None:
    rng = np.random.default_rng(9)
    periods, gold = {}, {}
    for index in range(12):
        centre = rng.normal(0, 1, 10)
        narrow, wide = 0.2, 0.2 + 0.1 * index
        widening = index % 2 == 0
        early = centre + rng.normal(0, narrow if widening else wide, (40, 10))
        late = centre + rng.normal(0, wide if widening else narrow, (40, 10))
        periods[f"word{index}"] = (early, late)
        gold[f"word{index}"] = float(index)

    values = build_agreement_values(compute_word_measures(periods))
    shuffled = compute_sample_agreements(periods, gold, size=40, repeats=1, seed=1)

    assert min(values["spread_change"].values()) >= 0
    assert compute_agreement(values["spread_change"], gold, resamples=200, seed=2).rho > 0.8
    assert shuffled["spread_change"][0] > 0.8
