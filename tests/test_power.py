"""The planted draws scored and summarised (``evaluation.power``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from interpretant.detection.contextual import MEASURES
from interpretant.evaluation.benchmarks import read_dwug_clusters, read_dwug_groupings
from interpretant.evaluation.planted import PlantedCase, PlantedSpec, build_sense_pool
from interpretant.evaluation.power import (
    add_rank_p_values,
    run_planted_case,
    run_spread_case,
    summarise_case_means,
    summarise_detection,
    summarise_means,
    summarise_rank_detection,
)
from tests.dwug_release import write_dwug_release

SPEC = PlantedSpec(usages_per_period=20, shares=(0.0, 0.5), repeats=4, shuffles=99, seed=11)


@pytest.fixture
def word(tmp_path: Path):
    vectors = write_dwug_release(tmp_path, {"fox_nn": {0: (30, 30), 1: (10, 14), 2: (8, 0)}})
    pool = build_sense_pool(
        "fox_nn", read_dwug_clusters(tmp_path)["fox_nn"], read_dwug_groupings(tmp_path)["fox_nn"]
    )
    return pool, vectors["fox_nn"]


def test_run_planted_case_scores_every_share_and_repeat(word) -> None:
    pool, vectors = word

    draws = run_planted_case(PlantedCase("fox_nn", 1), pool, vectors, SPEC, "closer")

    assert draws.height == 2 * 4
    assert set(draws["half"].to_list()) == {"closer"}
    assert all(f"{name}_p" in draws.columns for name in MEASURES)
    planted = draws.filter(pl.col("share") == 0.5)
    unplanted = draws.filter(pl.col("share") == 0.0)
    assert planted["j"].mean() > unplanted["j"].mean() + 0.05
    assert (planted["j_p"] <= 0.05).all()


def test_planted_draws_repeat_with_the_same_spec(word) -> None:
    pool, vectors = word

    first = run_planted_case(PlantedCase("fox_nn", 1), pool, vectors, SPEC)
    second = run_planted_case(PlantedCase("fox_nn", 1), pool, vectors, SPEC)

    assert first.equals(second)


def test_run_spread_case_widens_the_second_period(word) -> None:
    pool, vectors = word

    draws = run_spread_case(pool, vectors, 0.1, 1.0, SPEC)

    assert draws.height == 4
    assert set(draws["design"].to_list()) == {"spread"}
    assert (draws["spread_change"] > 0).all()


def test_rank_p_values_set_each_draw_against_other_words_unplanted_rises() -> None:
    draws = pl.DataFrame(
        {
            "word": ["a", "b", "c", "a"],
            "design": ["rise", "rise", "rise", "rise"],
            "share": [0.0, 0.0, 0.0, 0.5],
            "repeat": [0, 0, 0, 0],
            "j": [0.1, 0.2, 0.3, 0.25],
        }
    )

    ranked = add_rank_p_values(draws)

    # Word a's planted draw (0.25) against b and c at share 0 (0.2 and 0.3): one at or above it
    assert ranked["j_rank_p"].to_list()[3] == pytest.approx(2 / 3)
    assert ranked["j_rank_p"].to_list()[0] == pytest.approx(3 / 3)


def test_summaries_give_rates_with_intervals_and_means() -> None:
    draws = pl.DataFrame(
        {
            "case": ["x", "x", "y", "y"],
            "design": ["rise"] * 4,
            "half": ["closer", "closer", "more distant", "more distant"],
            "share": [0.5] * 4,
            "j": [0.1, 0.2, 0.3, 0.4],
            "j_p": [0.01, 0.2, 0.04, 0.03],
            "j_rank_p": [0.5, 0.01, 0.02, 0.9],
        }
    )

    detection = summarise_detection(draws, 0.05, measures=("j",))
    ranks = summarise_rank_detection(draws, 0.05)
    means = summarise_means(draws, measures=("j",))

    assert detection["rise"]["0.50"]["all"]["j"]["rate"] == pytest.approx(0.75)
    assert detection["rise"]["0.50"]["closer"]["j"]["rate"] == pytest.approx(0.5)
    low, high = detection["rise"]["0.50"]["all"]["j"]["interval"]
    assert low < 0.75 < high
    assert ranks["rise"]["0.50"]["rate"] == pytest.approx(0.5)
    assert means["rise"]["0.50"]["j"] == pytest.approx(0.25)
    assert summarise_case_means(draws) == {
        "x": {"0.50": pytest.approx(0.15)},
        "y": {"0.50": pytest.approx(0.35)},
    }


def test_draw_values_are_finite(word) -> None:
    pool, vectors = word

    draws = run_planted_case(PlantedCase("fox_nn", 0), pool, vectors, SPEC)

    assert np.isfinite(draws.select(list(MEASURES)).to_numpy()).all()
