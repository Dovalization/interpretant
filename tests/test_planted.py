"""The planted draws from DWUG-like sense clusters (``evaluation.planted``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from interpretant.detection.contextual import compute_spread, normalise_rows
from interpretant.evaluation.benchmarks import (
    read_dwug_clusters,
    read_dwug_groupings,
    read_dwug_judgments,
)
from interpretant.evaluation.planted import (
    CLOSER,
    MEDIAN,
    MORE_DISTANT,
    InfeasibleDrawError,
    PlantedCase,
    SensePool,
    add_isotropic_noise,
    build_sense_pool,
    compute_relatedness,
    draw_planted_periods,
    find_eligible_cases,
    find_noise_scale,
    plan_periods,
    plan_unplanted_periods,
    split_by_relatedness,
)
from tests.dwug_release import write_dwug_release

SENSES = {0: (30, 30), 1: (10, 14), 2: (8, 0), -1: (2, 1)}


@pytest.fixture
def release(tmp_path: Path) -> tuple[SensePool, dict[str, np.ndarray], Path]:
    vectors = write_dwug_release(tmp_path, {"fox_nn": SENSES})
    pool = build_sense_pool(
        "fox_nn", read_dwug_clusters(tmp_path)["fox_nn"], read_dwug_groupings(tmp_path)["fox_nn"]
    )
    return pool, vectors["fox_nn"], tmp_path


def test_build_sense_pool_leaves_out_noise_and_sorts_by_cluster_and_period(release) -> None:
    pool, _, _ = release

    assert sorted(pool.identifiers) == [0, 1, 2]
    assert pool.size == 92
    assert (pool.count(1, 1), pool.count(1, 2), pool.count(2, 2)) == (10, 14, 0)
    assert pool.share(1) == pytest.approx(24 / 92)


def test_plan_periods_raises_the_cluster_by_the_share_with_real_periods_matched(release) -> None:
    pool, _, _ = release

    early, late = plan_periods(pool, PlantedCase("fox_nn", 1), 0.2, 20)

    # p = 24/92: the early share is p − 0.1 (3 of 20), the late one p + 0.1 (7 of 20), each split
    # over the real periods as the cluster's 10 and 14 usages are
    assert early.planted == {1: {1: 1, 2: 2}}
    assert late.planted == {1: {1: 3, 2: 4}}
    assert early.others == {1: 9, 2: 8}
    assert late.others == {1: 7, 2: 6}


def test_plan_periods_lowers_the_falling_cluster_in_a_replacement(release) -> None:
    pool, _, _ = release

    early, late = plan_periods(pool, PlantedCase("fox_nn", 2, (1,)), 0.2, 20)

    assert sum(early.planted[2].values()) == 0 and sum(late.planted[2].values()) == 4
    assert sum(early.planted[1].values()) - sum(late.planted[1].values()) == 4


def test_plan_periods_refuses_a_cluster_too_small_for_the_share(release) -> None:
    pool, _, _ = release

    with pytest.raises(InfeasibleDrawError):
        plan_periods(pool, PlantedCase("fox_nn", 2), 0.5, 20)


def test_draw_planted_periods_draws_disjoint_periods_with_the_planned_counts(release) -> None:
    pool, _, root = release
    case = PlantedCase("fox_nn", 1)
    plans = plan_periods(pool, case, 0.2, 20)
    clusters = read_dwug_clusters(root)["fox_nn"]
    groupings = read_dwug_groupings(root)["fox_nn"]

    early, late = draw_planted_periods(pool, plans, (1,), np.random.default_rng(3))

    assert len(early) == len(late) == 20
    assert not set(early) & set(late)
    assert sum(clusters[identifier] == 1 for identifier in early) == 3
    assert sum(clusters[identifier] == 1 for identifier in late) == 7
    assert sum(groupings[identifier] == 1 for identifier in early) == 10
    assert sum(groupings[identifier] == 1 for identifier in late) == 10
    assert all(clusters[identifier] != -1 for identifier in early + late)


def test_draws_repeat_with_the_same_seed(release) -> None:
    pool, _, _ = release
    plans = plan_periods(pool, PlantedCase("fox_nn", 1), 0.3, 20)

    first = draw_planted_periods(pool, plans, (1,), np.random.default_rng(5))
    second = draw_planted_periods(pool, plans, (1,), np.random.default_rng(5))

    assert first == second


def test_find_eligible_cases_keeps_the_draws_possible_at_the_largest_share(release) -> None:
    pool, _, _ = release

    cases = find_eligible_cases({"fox_nn": pool}, 20, 0.5)

    assert {case.rising for case in cases if case.design == "rise"} == {0, 1}
    for case in cases:
        plan_periods(pool, case, 0.5, 20)


def test_unplanted_periods_take_half_from_each_real_period(release) -> None:
    pool, _, _ = release

    early, late = plan_unplanted_periods(pool, 20)

    assert early.others == late.others == {1: 10, 2: 10}
    assert early.planted == {}


def test_compute_relatedness_averages_the_judged_pairs_across_the_clusters(release) -> None:
    pool, _, root = release
    judgments = read_dwug_judgments(root)["fox_nn"]

    mean, pairs = compute_relatedness(PlantedCase("fox_nn", 1), pool, judgments)

    # The fixture judges a pair across two senses 1
    assert mean == pytest.approx(1.0)
    assert pairs > 0


def test_split_by_relatedness_halves_at_the_median_and_leaves_out_thin_cases() -> None:
    relatedness = {"a": (2.0, 12), "b": (3.0, 12), "c": (2.5, 12), "d": (1.0, 3)}

    halves = split_by_relatedness(relatedness, 10)

    assert halves == {"a": MORE_DISTANT, "b": CLOSER, "c": MEDIAN}


def test_noise_scale_raises_the_spread_by_the_asked_amount(release) -> None:
    _, vectors, _ = release
    unit = normalise_rows(np.vstack(list(vectors.values())))

    scale = find_noise_scale(unit, 0.05, np.random.default_rng(7))
    noisy = add_isotropic_noise(unit, scale, np.random.default_rng(8))

    assert compute_spread(noisy) - compute_spread(unit) == pytest.approx(0.05, abs=0.02)
