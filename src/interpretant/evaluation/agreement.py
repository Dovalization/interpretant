"""How the change measures agree with DWUG's human graded change (step I3, part 1).

Each measure is computed for every word on its two periods, and its rank correlation with the
graded change is given with a BCa interval over words and the range when one word is left out;
then with the periods shuffled, to see how much of the agreement is the word's variety of uses,
and on small samples of each period. A frequency baseline sets the change of the word's frequency
between the two periods' corpora against the same scores (``docs/benchmark_measures.md``).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from math import log
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import spearmanr

from interpretant.detection.contextual import (
    MEASURES,
    build_pooled_usages,
    compute_split_measures,
)
from interpretant.detection.significance import compute_bca_interval, draw_split_masks
from interpretant.evaluation.seeds import build_seed

Periods = tuple[NDArray[np.floating[Any]], NDArray[np.floating[Any]]]
# Graded change has no direction, so a measure with a sign (the late spread less the early one) is
# set against it by its size (docs/benchmark_measures.md, the note of 2026-12-05)
UNSIGNED_MEASURES = frozenset({"spread_change"})


@dataclass(frozen=True)
class AgreementResult:
    """A measure's rank correlation with the graded change, with its interval and its range."""

    rho: float
    interval: tuple[float, float]
    leave_one_out: tuple[float, float]
    words: int


def compute_word_measures(periods_by_word: Mapping[str, Periods]) -> dict[str, dict[str, float]]:
    """Every measure for each word, early period against late."""
    return {word: _measure(early, late) for word, (early, late) in periods_by_word.items()}


def build_agreement_values(
    measures_by_word: Mapping[str, Mapping[str, float]],
) -> dict[str, dict[str, float]]:
    """Each measure's values by word as they are set against graded change.

    A signed measure (``UNSIGNED_MEASURES``) enters by its absolute value.
    """
    return {
        name: {
            word: abs(measures[name]) if name in UNSIGNED_MEASURES else measures[name]
            for word, measures in measures_by_word.items()
        }
        for name in MEASURES
    }


def compute_agreement(
    values: Mapping[str, float], gold: Mapping[str, float], *, resamples: int, seed: int
) -> AgreementResult:
    """Spearman's rho with the gold scores over their shared words, with its range.

    The interval is BCa's 95% from resampled words; the range is the lowest and highest rho with
    one word left out.
    """
    words = sorted(set(values) & set(gold))
    measured = np.array([values[word] for word in words])
    scores = np.array([gold[word] for word in words])
    leave_one_out = [
        _rho(np.delete(measured, index), np.delete(scores, index)) for index in range(len(words))
    ]
    return AgreementResult(
        rho=_rho(measured, scores),
        interval=compute_bca_interval(_rho, (measured, scores), resamples=resamples, seed=seed),
        leave_one_out=(min(leave_one_out), max(leave_one_out)),
        words=len(words),
    )


def compute_shuffled_agreements(
    periods_by_word: Mapping[str, Periods], gold: Mapping[str, float], *, shuffles: int, seed: int
) -> dict[str, NDArray[np.float64]]:
    """Each measure's rho with the gold scores when every word's periods are shuffled.

    Each shuffle reassigns every word's usages at random to two periods of the original sizes; a
    word's sense clusters are computed once on its pooled usages.
    """
    words = sorted(set(periods_by_word) & set(gold))
    values: dict[str, list[NDArray[np.float64]]] = {name: [] for name in MEASURES}
    for word in words:
        early, late = periods_by_word[word]
        pooled = build_pooled_usages(np.vstack([early, late]))
        rng = np.random.default_rng(build_seed(seed, "shuffled periods", word))
        masks = draw_split_masks(len(early), len(early) + len(late), shuffles, rng)
        scores = compute_split_measures(pooled, masks)
        for name in MEASURES:
            values[name].append(scores[name])
    return _rhos_by_draw(values, [gold[word] for word in words])


def compute_sample_agreements(
    periods_by_word: Mapping[str, Periods],
    gold: Mapping[str, float],
    *,
    size: int,
    repeats: int,
    seed: int,
) -> dict[str, NDArray[np.float64]]:
    """Each measure's rho with the gold scores on samples of ``size`` usages from each period.

    Each period's sample is drawn without replacement, and holds all of the period's usages where
    it has fewer.
    """
    words = sorted(set(periods_by_word) & set(gold))
    values: dict[str, list[NDArray[np.float64]]] = {name: [] for name in MEASURES}
    for word in words:
        early, late = periods_by_word[word]
        rng = np.random.default_rng(build_seed(seed, "small samples", size, word))
        draws = [
            _measure(_sample(early, size, rng), _sample(late, size, rng)) for _ in range(repeats)
        ]
        for name in MEASURES:
            values[name].append(np.array([draw[name] for draw in draws]))
    return _rhos_by_draw(values, [gold[word] for word in words])


def summarise_rhos(rhos: NDArray[np.float64]) -> dict[str, float]:
    """The median rho over draws, with its 5th and 95th percentiles."""
    return {
        "median": float(np.median(rhos)),
        "p5": float(np.quantile(rhos, 0.05)),
        "p95": float(np.quantile(rhos, 0.95)),
    }


def find_frequency_token(word: str, targets: Collection[str]) -> str:
    """The token a word is counted by in SemEval-2020's lemma corpora.

    SemEval's targets carry their part of speech (``attack_nn``); any other word is counted by its
    bare lemma, which can merge parts of speech.
    """
    if word in targets:
        return word
    return word.rsplit("_", 1)[0]


def count_tokens(lines: Iterable[str], tokens: Collection[str]) -> tuple[Counter[str], int]:
    """How often each token occurs in whitespace-tokenised lines, and the lines' token count."""
    counts: Counter[str] = Counter()
    total = 0
    wanted = set(tokens)
    for line in lines:
        line_tokens = line.split()
        total += len(line_tokens)
        counts.update(token for token in line_tokens if token in wanted)
    return counts, total


def compute_frequency_changes(
    tokens_by_word: Mapping[str, str],
    first: tuple[Counter[str], int],
    second: tuple[Counter[str], int],
) -> dict[str, float]:
    """Each word's absolute log ratio of its frequency per million tokens, second against first.

    A word that one corpus never holds has no ratio and is left out.
    """
    (first_counts, first_total), (second_counts, second_total) = first, second
    changes = {}
    for word, token in tokens_by_word.items():
        if not first_counts[token] or not second_counts[token]:
            continue
        first_rate = first_counts[token] / first_total * 1_000_000
        second_rate = second_counts[token] / second_total * 1_000_000
        changes[word] = abs(log(second_rate / first_rate))
    return changes


def _measure(early: NDArray[np.floating[Any]], late: NDArray[np.floating[Any]]) -> dict[str, float]:
    pooled = build_pooled_usages(np.vstack([early, late]))
    mask = np.arange(len(early) + len(late)) < len(early)
    scores = compute_split_measures(pooled, mask)
    return {name: float(scores[name][0]) for name in MEASURES}


def _sample(
    vectors: NDArray[np.floating[Any]], size: int, rng: np.random.Generator
) -> NDArray[np.floating[Any]]:
    if len(vectors) <= size:
        return vectors
    return vectors[np.sort(rng.choice(len(vectors), size=size, replace=False))]


def _rho(measured: NDArray[np.float64], scores: NDArray[np.float64]) -> float:
    return float(spearmanr(measured, scores).statistic)


def _rhos_by_draw(
    values: Mapping[str, list[NDArray[np.float64]]], scores: list[float]
) -> dict[str, NDArray[np.float64]]:
    """Each measure's rho over words for every draw, from each word's values by draw."""
    gold = np.array(scores)
    rhos = {}
    for name, by_word in values.items():
        draws = np.vstack(by_word)
        if name in UNSIGNED_MEASURES:
            draws = np.abs(draws)
        rhos[name] = np.array([_rho(draws[:, index], gold) for index in range(draws.shape[1])])
    return rhos
