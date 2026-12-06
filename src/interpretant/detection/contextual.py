"""Change measures between two periods of a word's usages, from their contextual vectors.

Rows are usages. APD, J and PRT are round U's (``docs/decision_agenda.md``, step 6): APD is the
mean cosine distance over pairs across the periods, J is APD less the mean of the two periods'
spreads (the mean distance over distinct pairs within a period), and PRT is the cosine distance
between the periods' mean vectors. Track B's three candidates are in their first versions
(``docs/benchmark_measures.md``): the energy distance, novelty and sense shares. For the shuffle
test every measure is also computed for many splits of the same pooled usages at once, from
matrices built once (``build_pooled_usages``, ``compute_split_measures``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eigh
from scipy.sparse.csgraph import laplacian
from scipy.special import rel_entr
from sklearn.cluster import spectral_clustering

MEASURES = (
    "j",
    "apd",
    "prt",
    "spread_level",
    "spread_change",
    "energy",
    "novelty",
    "sense_shares",
)
# Track B's sense-share candidate picks its number of clusters in this range by the eigengap
SMALLEST_CLUSTER_COUNT = 2
LARGEST_CLUSTER_COUNT = 8
# Splits are scored in chunks so the novelty's split-by-usage-by-usage array stays small
_CHUNK_ELEMENTS = 4_000_000

FloatVectors = NDArray[np.floating[Any]]


@dataclass(frozen=True)
class PooledUsages:
    """Two periods' usages pooled, with the matrices every measure reads.

    Attributes:
        unit_similarities: cosine similarities between the pooled usages.
        raw_similarities: dot products of the vectors as given, for PRT's mean vectors, which
            round U took from the vectors as the encoder returned them.
        distances: Euclidean distances between the unit vectors, for the energy distance.
        sense_labels: each usage's cluster, from spectral clustering on the pooled usages.
    """

    unit_similarities: NDArray[np.float64]
    raw_similarities: NDArray[np.float64]
    distances: NDArray[np.float64]
    sense_labels: NDArray[np.int64]


def compute_apd(first: FloatVectors, second: FloatVectors) -> float:
    """The mean cosine distance over every pair of one usage from each period (APD)."""
    first_unit, second_unit = normalise_rows(first), normalise_rows(second)
    return float(1 - (first_unit @ second_unit.T).mean())


def compute_spread(vectors: FloatVectors) -> float:
    """The mean cosine distance over every pair of distinct usages in one period."""
    unit = normalise_rows(vectors)
    similarities = unit @ unit.T
    count = len(unit)
    return float(1 - (similarities.sum() - np.trace(similarities)) / (count * (count - 1)))


def compute_j(first: FloatVectors, second: FloatVectors) -> float:
    """APD less the mean of the two periods' spreads: distance their variety does not explain."""
    within = (compute_spread(first) + compute_spread(second)) / 2
    return compute_apd(first, second) - within


def compute_prt(first: FloatVectors, second: FloatVectors) -> float:
    """The cosine distance between the two periods' mean vectors (PRT)."""
    first_mean = np.asarray(first, dtype=np.float64).mean(axis=0)
    second_mean = np.asarray(second, dtype=np.float64).mean(axis=0)
    cosine = first_mean @ second_mean / (np.linalg.norm(first_mean) * np.linalg.norm(second_mean))
    return float(1 - cosine)


def build_pooled_usages(vectors: FloatVectors) -> PooledUsages:
    """The similarity and distance matrices of the pooled usages, and their sense clusters."""
    raw = np.asarray(vectors, dtype=np.float64)
    unit = normalise_rows(raw)
    unit_similarities = unit @ unit.T
    distances = np.sqrt(np.clip(2 * (1 - unit_similarities), 0, None))
    np.fill_diagonal(distances, 0.0)
    return PooledUsages(
        unit_similarities=unit_similarities,
        raw_similarities=raw @ raw.T,
        distances=distances,
        sense_labels=cluster_senses(unit_similarities),
    )


def compute_split_measures(
    pooled: PooledUsages, early_masks: NDArray[np.bool_]
) -> dict[str, NDArray[np.float64]]:
    """Every measure for each split of the pooled usages, one value per split.

    Args:
        pooled: the pooled usages' matrices.
        early_masks: one row per split, marking the usages of the early period; the others are
            the late period's. Each period needs at least two usages.

    Returns:
        Each measure's values, one per row of ``early_masks``, in ``MEASURES``'s keys. The spread
        change is the late spread less the early one; novelty reads the late period as the new one.

    Raises:
        ValueError: if a split leaves a period with fewer than two usages.
    """
    masks = np.atleast_2d(early_masks)
    early_counts = masks.sum(axis=1)
    if (early_counts < 2).any() or (masks.shape[1] - early_counts < 2).any():
        raise ValueError("every split needs at least two usages in each period")
    chunk_size = max(1, _CHUNK_ELEMENTS // masks.shape[1] ** 2)
    chunks = [
        _score_splits(pooled, masks[start : start + chunk_size])
        for start in range(0, len(masks), chunk_size)
    ]
    return {name: np.concatenate([chunk[name] for chunk in chunks]) for name in MEASURES}


def cluster_senses(similarities: NDArray[np.float64]) -> NDArray[np.int64]:
    """Spectral clusters of usages, with the number of clusters chosen by the largest eigengap.

    The affinity is the cosine similarity clipped at 0, with no self-loops. The number of
    clusters is the k from 2 to 8 with the largest gap between the k-th and (k+1)-th smallest
    eigenvalues of the normalised Laplacian (von Luxburg 2007); scikit-learn's spectral clustering
    then assigns the labels by QR (Damle, Minden and Ying 2019), with no random restarts.

    Raises:
        ValueError: if there are too few usages to compare cluster counts up to 8.
    """
    if len(similarities) <= LARGEST_CLUSTER_COUNT + 1:
        raise ValueError(f"clustering needs more than {LARGEST_CLUSTER_COUNT + 1} usages")
    affinity = np.clip(similarities, 0, None)
    np.fill_diagonal(affinity, 0.0)
    eigenvalues = eigh(
        laplacian(affinity, normed=True),
        eigvals_only=True,
        subset_by_index=[0, LARGEST_CLUSTER_COUNT],
    )
    gaps = (
        eigenvalues[SMALLEST_CLUSTER_COUNT : LARGEST_CLUSTER_COUNT + 1]
        - eigenvalues[SMALLEST_CLUSTER_COUNT - 1 : LARGEST_CLUSTER_COUNT]
    )
    cluster_count = SMALLEST_CLUSTER_COUNT + int(np.argmax(gaps))
    labels = spectral_clustering(
        affinity, n_clusters=cluster_count, assign_labels="cluster_qr", random_state=0
    )
    return np.asarray(labels, dtype=np.int64)


def normalise_rows(vectors: FloatVectors) -> NDArray[np.float64]:
    """The vectors scaled to unit length, as 64-bit floats."""
    rows = np.asarray(vectors, dtype=np.float64)
    unit: NDArray[np.float64] = rows / np.linalg.norm(rows, axis=1, keepdims=True)
    return unit


def _score_splits(pooled: PooledUsages, masks: NDArray[np.bool_]) -> dict[str, NDArray[np.float64]]:
    early = masks.astype(np.float64)
    late = 1.0 - early
    early_counts, late_counts = early.sum(axis=1), late.sum(axis=1)

    similarities = pooled.unit_similarities
    diagonal = np.diag(similarities)
    early_early, late_late, early_late = _pair_sums(similarities, early, late)
    apd = 1 - early_late / (early_counts * late_counts)
    early_spread = 1 - (early_early - early @ diagonal) / (early_counts * (early_counts - 1))
    late_spread = 1 - (late_late - late @ diagonal) / (late_counts * (late_counts - 1))
    spread_level = (early_spread + late_spread) / 2

    raw_early, raw_late, raw_across = _pair_sums(pooled.raw_similarities, early, late)
    prt = 1 - raw_across / np.sqrt(raw_early * raw_late)

    distance_early, distance_late, distance_across = _pair_sums(pooled.distances, early, late)
    energy = (
        2 * distance_across / (early_counts * late_counts)
        - distance_early / (early_counts * (early_counts - 1))
        - distance_late / (late_counts * (late_counts - 1))
    )
    return {
        "j": apd - spread_level,
        "apd": apd,
        "prt": prt,
        "spread_level": spread_level,
        "spread_change": late_spread - early_spread,
        "energy": energy,
        "novelty": _novelty(similarities, masks),
        "sense_shares": _sense_share_divergence(pooled.sense_labels, early, late),
    }


def _pair_sums(
    matrix: NDArray[np.float64], early: NDArray[np.float64], late: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    early_rows, late_rows = early @ matrix, late @ matrix
    return (
        (early_rows * early).sum(axis=1),
        (late_rows * late).sum(axis=1),
        (early_rows * late).sum(axis=1),
    )


def _novelty(similarities: NDArray[np.float64], masks: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Late usages' mean distance to their nearest early usage, less early usages' to theirs."""
    without_self = similarities.copy()
    np.fill_diagonal(without_self, -np.inf)
    nearest_early = np.where(masks[:, None, :], without_self[None, :, :], -np.inf).max(axis=2)
    distance = 1 - nearest_early
    late_mean = np.where(masks, 0.0, distance).sum(axis=1) / (~masks).sum(axis=1)
    early_mean = np.where(masks, distance, 0.0).sum(axis=1) / masks.sum(axis=1)
    return np.asarray(late_mean - early_mean, dtype=np.float64)


def _sense_share_divergence(
    labels: NDArray[np.int64], early: NDArray[np.float64], late: NDArray[np.float64]
) -> NDArray[np.float64]:
    """The Jensen-Shannon divergence (base 2) between the periods' cluster shares."""
    one_hot = np.eye(labels.max() + 1)[labels]
    early_shares = early @ one_hot / early.sum(axis=1, keepdims=True)
    late_shares = late @ one_hot / late.sum(axis=1, keepdims=True)
    middle = (early_shares + late_shares) / 2
    divergence = (rel_entr(early_shares, middle) + rel_entr(late_shares, middle)).sum(axis=1) / 2
    return np.asarray(divergence / np.log(2), dtype=np.float64)
