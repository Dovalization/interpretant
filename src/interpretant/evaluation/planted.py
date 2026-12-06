"""Planted changes in sense shares, drawn from DWUG's human sense clusters (step I3).

Two artificial periods are drawn from one word's clustered usages, and one cluster's share is
made higher in the second (``docs/benchmark_measures.md``, part 2). In a rise, cluster c gains at
the expense of all the others; in a replacement, c gains at the expense of one other cluster d.
Both artificial periods take the same number of usages from each real period (DWUG's groupings),
so the real change between them cannot leak in. The spread-only case adds isotropic noise to the
second period instead, which widens it without moving a sense.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import median

import numpy as np
from numpy.typing import NDArray

from interpretant.detection.contextual import FloatVectors, compute_spread, normalise_rows

NOISE_CLUSTER = -1
REAL_PERIODS = (1, 2)
CLOSER = "closer"
MORE_DISTANT = "more distant"
MEDIAN = "median"
# The bisection's bounds on the noise scale, which is relative to unit vectors
_LARGEST_NOISE_SCALE = 64.0
_BISECTION_STEPS = 60


class InfeasibleDrawError(ValueError):
    """A planted draw that the word's usages cannot supply."""


@dataclass(frozen=True)
class SensePool:
    """One word's usages in a sense cluster, by cluster and real period, in sorted order."""

    word: str
    identifiers: Mapping[int, Mapping[int, Sequence[str]]]

    @property
    def size(self) -> int:
        """The number of clustered usages."""
        return sum(
            len(by_period)
            for clusters in self.identifiers.values()
            for by_period in clusters.values()
        )

    def count(self, cluster: int, period: int) -> int:
        """The cluster's usages in one real period."""
        return len(self.identifiers[cluster].get(period, ()))

    def share(self, cluster: int) -> float:
        """The cluster's natural share of the word's clustered usages."""
        return sum(self.count(cluster, period) for period in REAL_PERIODS) / self.size

    def members(self, clusters: Sequence[int]) -> set[str]:
        """The identifiers of the given clusters' usages."""
        return {
            identifier
            for cluster in clusters
            for by_period in self.identifiers[cluster].values()
            for identifier in by_period
        }


@dataclass(frozen=True)
class PlantedCase:
    """One planted change: cluster ``rising`` gains, at the expense of ``falling`` or of all."""

    word: str
    rising: int
    falling: tuple[int, ...] = ()

    @property
    def design(self) -> str:
        """``rise`` (at the expense of all other clusters) or ``replacement`` (of one)."""
        return "replacement" if self.falling else "rise"

    @property
    def name(self) -> str:
        """The case's name, as the draw keys and the tables give it."""
        clusters = "-".join(str(cluster) for cluster in (self.rising, *self.falling))
        return f"{self.word}/{self.design}/{clusters}"


@dataclass(frozen=True)
class PeriodPlan:
    """How many usages one artificial period takes from each source, by real period.

    Attributes:
        planted: each planted cluster's count, by real period.
        others: the count from the word's other clusters, by real period.
    """

    planted: Mapping[int, Mapping[int, int]]
    others: Mapping[int, int]


@dataclass(frozen=True)
class PlantedSpec:
    """The planted draws' design: sizes, shares, repeats and shuffles, and the step's seed."""

    usages_per_period: int
    shares: tuple[float, ...]
    repeats: int
    shuffles: int
    seed: int


def build_sense_pool(
    word: str, clusters: Mapping[str, int], groupings: Mapping[str, int]
) -> SensePool:
    """A word's clustered usages by cluster and real period; DWUG's noise is left out."""
    identifiers: dict[int, dict[int, list[str]]] = {}
    for identifier in sorted(clusters):
        cluster = clusters[identifier]
        if cluster == NOISE_CLUSTER:
            continue
        identifiers.setdefault(cluster, {}).setdefault(groupings[identifier], []).append(identifier)
    return SensePool(word, identifiers)


def plan_periods(
    pool: SensePool, case: PlantedCase, share: float, usages_per_period: int
) -> tuple[PeriodPlan, PeriodPlan]:
    """The two artificial periods' counts for a planted case at one share.

    Cluster c's share in the early period is max(0, p − s/2) and s more in the late one (if that
    would pass 1, 1 − s and 1); in a replacement, d falls by the same share from max(0, p_d − s/2)
    + s. Each planted count is round(share × n), drawn from the real periods in proportion to the
    cluster's own counts there; the other clusters fill each period so both hold the same count
    from each real period, as close to half and half as the planted counts allow.

    Raises:
        InfeasibleDrawError: if the word's usages cannot supply the draw.
    """
    early_shares, late_shares = _planted_shares(pool, case, share)
    early = _split_by_period(pool, early_shares, usages_per_period)
    late = _split_by_period(pool, late_shares, usages_per_period)
    for cluster in early:
        for period in REAL_PERIODS:
            if early[cluster][period] + late[cluster][period] > pool.count(cluster, period):
                raise InfeasibleDrawError(f"{case.name}: cluster {cluster} is too small")
    early_planted = {
        period: sum(counts[period] for counts in early.values()) for period in REAL_PERIODS
    }
    late_planted = {
        period: sum(counts[period] for counts in late.values()) for period in REAL_PERIODS
    }
    targets = _period_targets(early_planted, late_planted, usages_per_period, case)
    planted_clusters = (case.rising, *case.falling)
    for period in REAL_PERIODS:
        available = sum(
            pool.count(cluster, period)
            for cluster in pool.identifiers
            if cluster not in planted_clusters
        )
        needed = 2 * targets[period] - early_planted[period] - late_planted[period]
        if needed > available:
            raise InfeasibleDrawError(f"{case.name}: too few other usages in period {period}")
    return (
        PeriodPlan(
            early, {period: targets[period] - early_planted[period] for period in REAL_PERIODS}
        ),
        PeriodPlan(
            late, {period: targets[period] - late_planted[period] for period in REAL_PERIODS}
        ),
    )


def plan_unplanted_periods(
    pool: SensePool, usages_per_period: int
) -> tuple[PeriodPlan, PeriodPlan]:
    """Two artificial periods drawn the same way from every cluster, for the spread-only case.

    Raises:
        InfeasibleDrawError: if a real period holds too few usages.
    """
    half = usages_per_period // 2
    targets = {1: half, 2: usages_per_period - half}
    for period in REAL_PERIODS:
        available = sum(pool.count(cluster, period) for cluster in pool.identifiers)
        if 2 * targets[period] > available:
            raise InfeasibleDrawError(f"{pool.word}: too few usages in period {period}")
    plan = PeriodPlan({}, targets)
    return plan, plan


def find_eligible_cases(
    pools: Mapping[str, SensePool], usages_per_period: int, largest_share: float
) -> list[PlantedCase]:
    """Every rise and every ordered replacement whose draw is possible at the largest share."""
    cases = []
    for word in sorted(pools):
        pool = pools[word]
        clusters = sorted(pool.identifiers)
        candidates = [PlantedCase(word, cluster) for cluster in clusters] + [
            PlantedCase(word, rising, (falling,))
            for rising in clusters
            for falling in clusters
            if rising != falling
        ]
        for case in candidates:
            try:
                plan_periods(pool, case, largest_share, usages_per_period)
            except InfeasibleDrawError:
                continue
            cases.append(case)
    return cases


def draw_planted_periods(
    pool: SensePool,
    plans: tuple[PeriodPlan, PeriodPlan],
    case_clusters: Sequence[int],
    rng: np.random.Generator,
) -> tuple[list[str], list[str]]:
    """The two artificial periods' usage identifiers, drawn without replacement and disjoint.

    ``case_clusters`` are the planted clusters, left out of the other clusters' fill.
    """
    early_plan, late_plan = plans
    early: list[str] = []
    late: list[str] = []
    for cluster in sorted(set(early_plan.planted) | set(late_plan.planted)):
        for period in REAL_PERIODS:
            _draw_into(
                pool.identifiers[cluster].get(period, ()),
                early_plan.planted[cluster][period],
                late_plan.planted[cluster][period],
                (early, late),
                rng,
            )
    for period in REAL_PERIODS:
        others = [
            identifier
            for cluster in sorted(pool.identifiers)
            if cluster not in case_clusters
            for identifier in pool.identifiers[cluster].get(period, ())
        ]
        _draw_into(others, early_plan.others[period], late_plan.others[period], (early, late), rng)
    return early, late


def compute_relatedness(
    case: PlantedCase, pool: SensePool, judgments: Mapping[tuple[str, str], float]
) -> tuple[float, int]:
    """The mean human judgment between the rising cluster and what it gains against.

    For a rise that is every other cluster's usages, for a replacement the falling cluster's.

    Returns:
        The mean judgment over the judged pairs (NaN when there are none) and their count.
    """
    rising = pool.members([case.rising])
    others = pool.members(
        case.falling or [cluster for cluster in pool.identifiers if cluster != case.rising]
    )
    values = [
        mean
        for (first, second), mean in judgments.items()
        if (first in rising and second in others) or (second in rising and first in others)
    ]
    if not values:
        return float("nan"), 0
    return sum(values) / len(values), len(values)


def split_by_relatedness(
    relatedness: Mapping[str, tuple[float, int]], minimum_pairs: int
) -> dict[str, str]:
    """Each case's half by relatedness: closer above the median, more distant below.

    Cases with fewer than ``minimum_pairs`` judged pairs are left out of the split; a case exactly
    at the median (with an odd count) is in neither half.
    """
    judged = {name: mean for name, (mean, pairs) in relatedness.items() if pairs >= minimum_pairs}
    if not judged:
        return {}
    middle = median(judged.values())
    return {name: _half(mean, middle) for name, mean in judged.items()}


def find_noise_scale(
    unit_vectors: FloatVectors, spread_rise: float, rng: np.random.Generator
) -> float:
    """The scale of isotropic Gaussian noise that raises the vectors' spread by ``spread_rise``.

    The noise has the given scale as its expected length against unit vectors; the vectors are
    normalised again after it is added. The scale is found by bisection on one draw of noise.

    Raises:
        ValueError: if no scale within the bounds raises the spread that far.
    """
    unit = normalise_rows(unit_vectors)
    noise = rng.standard_normal(unit.shape) / np.sqrt(unit.shape[1])
    base = compute_spread(unit)

    def rise(scale: float) -> float:
        return compute_spread(normalise_rows(unit + scale * noise)) - base

    if rise(_LARGEST_NOISE_SCALE) < spread_rise:
        raise ValueError(
            f"no noise scale up to {_LARGEST_NOISE_SCALE} raises the spread by {spread_rise}"
        )
    lower, upper = 0.0, _LARGEST_NOISE_SCALE
    for _ in range(_BISECTION_STEPS):
        middle = (lower + upper) / 2
        if rise(middle) < spread_rise:
            lower = middle
        else:
            upper = middle
    return (lower + upper) / 2


def add_isotropic_noise(
    unit_vectors: FloatVectors, scale: float, rng: np.random.Generator
) -> NDArray[np.float64]:
    """The vectors with isotropic Gaussian noise of the given scale added, normalised again."""
    unit = normalise_rows(unit_vectors)
    noise = rng.standard_normal(unit.shape) / np.sqrt(unit.shape[1])
    return normalise_rows(unit + scale * noise)


def _half(mean: float, middle: float) -> str:
    if mean > middle:
        return CLOSER
    if mean < middle:
        return MORE_DISTANT
    return MEDIAN


def _planted_shares(
    pool: SensePool, case: PlantedCase, share: float
) -> tuple[dict[int, float], dict[int, float]]:
    rising_early, rising_late = _rising_shares(pool.share(case.rising), share)
    if not case.falling:
        return {case.rising: rising_early}, {case.rising: rising_late}
    falling = case.falling[0]
    falling_late = max(0.0, pool.share(falling) - share / 2)
    falling_early = falling_late + share
    if rising_early + falling_early > 1:
        raise InfeasibleDrawError(f"{case.name}: the two clusters' shares pass 1")
    return (
        {case.rising: rising_early, falling: falling_early},
        {case.rising: rising_late, falling: falling_late},
    )


def _rising_shares(natural: float, share: float) -> tuple[float, float]:
    early = max(0.0, natural - share / 2)
    late = early + share
    if late > 1:
        return 1 - share, 1.0
    return early, late


def _split_by_period(
    pool: SensePool, shares: Mapping[int, float], usages_per_period: int
) -> dict[int, dict[int, int]]:
    """Each planted cluster's count, split over the real periods as the cluster's own counts are."""
    split: dict[int, dict[int, int]] = {}
    for cluster, share in shares.items():
        count = round(share * usages_per_period)
        first, second = pool.count(cluster, 1), pool.count(cluster, 2)
        if count > first + second:
            raise InfeasibleDrawError(f"{pool.word}: cluster {cluster} holds fewer than {count}")
        in_first = round(count * first / (first + second)) if count else 0
        in_first = min(max(in_first, count - second), first)
        split[cluster] = {1: in_first, 2: count - in_first}
    return split


def _period_targets(
    early_planted: Mapping[int, int],
    late_planted: Mapping[int, int],
    usages_per_period: int,
    case: PlantedCase,
) -> dict[int, int]:
    """Each real period's count in both artificial periods, as close to half as possible."""
    lowest_first = max(early_planted[1], late_planted[1])
    lowest_second = max(early_planted[2], late_planted[2])
    first = min(max(usages_per_period // 2, lowest_first), usages_per_period - lowest_second)
    if first < lowest_first or usages_per_period - first < lowest_second:
        raise InfeasibleDrawError(f"{case.name}: the planted usages exceed a period")
    return {1: first, 2: usages_per_period - first}


def _draw_into(
    candidates: Sequence[str],
    early_count: int,
    late_count: int,
    periods: tuple[list[str], list[str]],
    rng: np.random.Generator,
) -> None:
    chosen = rng.choice(len(candidates), size=early_count + late_count, replace=False)
    periods[0].extend(candidates[index] for index in chosen[:early_count])
    periods[1].extend(candidates[index] for index in chosen[early_count:])
