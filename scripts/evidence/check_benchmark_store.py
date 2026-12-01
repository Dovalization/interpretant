"""Check the benchmarks' vector store against round U (docs/inference_phase.md, step I2's bar).

The bar, fixed in the plan before the store was built:
- DWUG EN's usages encoded by the new stage reproduce round U's agreements with the human graded
  change score (Spearman over the 46 words): APD 0.864 and J 0.539, each within ``TOLERANCE``.
- Encoding twice gives the same vectors.

This script reads the store that ``encode_benchmarks`` wrote and computes APD, PRT and J per word
with round U's own functions (``interpretant.drift.pairs``). It then encodes a seeded sample of
usages again, with the encoder settings in params.yaml.

Two vectors count as the same when their cosine similarity is at least ``SAME_VECTOR_COSINE``. A
GPU may round the last bits differently when a batch holds other usages, and the store keeps 16-bit
floats, so exact equality is reported but is not the bar.

With ``--round-u FILE`` (round U's cache of vectors, ``data/drift/pairs_dwug_en_2.0.1.npz``), it
also compares each usage's stored vector with round U's.

Run on the runner from the repository root:
``python scripts/evidence/check_benchmark_store.py --out FILE [--round-u FILE]``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.stats import spearmanr

from interpretant.catalog.config import read_catalog
from interpretant.catalog.vectors import build_encoder_folder, build_word_folder, load_vectors
from interpretant.drift.pairs import (
    across_minus_within,
    average_pairwise_distance,
    prototype_distance,
)
from interpretant.embeddings.encoders import XL_LEXEME_SPEC, XLLexeme
from interpretant.evaluation.benchmarks import dwug_graded_change, read_dwug_identified_usages
from interpretant.pipelines.params import EncodeUsagesSettings

# Round U's agreements (docs/experiments.md, "Round U"), and the two the bar holds to
ROUND_U = {"APD": 0.864, "PRT": 0.650, "J": 0.539}
BAR_MEASURES = ("APD", "J")
TOLERANCE = 0.01
SEED = 20261416
REENCODED = 200
SAME_VECTOR_COSINE = 0.9999
# The release's own folder inside the unzipped archive
DWUG_EN_FOLDER = "dwug_en"
MEASURES: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "APD": average_pairwise_distance,
    "PRT": prototype_distance,
    "J": across_minus_within,
}

Vectors = NDArray[np.float32]


def read_groupings(root: Path) -> dict[str, list[tuple[str, int]]]:
    """Each word's usages as (identifier, grouping), in the release's row order.

    Round U encoded each word's usages period by period in this order, so its cached vectors line
    up with it.
    """
    groupings: dict[str, list[tuple[str, int]]] = {}
    for path in sorted((root / "data").glob("*/uses.csv")):
        with path.open(encoding="utf-8") as table:
            for row in csv.DictReader(table, delimiter="\t", quoting=csv.QUOTE_NONE):
                groupings.setdefault(row["lemma"], []).append(
                    (row["identifier"], int(row["grouping"]))
                )
    return groupings


def split_periods(
    stored: Mapping[str, Vectors], rows: Sequence[tuple[str, int]]
) -> dict[int, Vectors]:
    """A word's stored vectors by grouping, each period's rows in the release's order."""
    by_period: dict[int, list[Vectors]] = {}
    for identifier, grouping in rows:
        by_period.setdefault(grouping, []).append(stored[identifier])
    return {grouping: np.vstack(period) for grouping, period in sorted(by_period.items())}


def measure_agreements(
    vectors: Mapping[str, Mapping[int, Vectors]], gold: Mapping[str, float]
) -> dict[str, float]:
    """Each measure's Spearman agreement with the graded change score, over the gold words."""
    words = sorted(gold)
    return {
        name: float(
            spearmanr(
                [measure(vectors[word][1], vectors[word][2]) for word in words],
                [gold[word] for word in words],
            ).statistic
        )
        for name, measure in MEASURES.items()
    }


def meets_bar(agreements: Mapping[str, float]) -> bool:
    """Whether APD and J are each within ``TOLERANCE`` of round U's."""
    return all(abs(agreements[name] - ROUND_U[name]) <= TOLERANCE for name in BAR_MEASURES)


def row_cosines(first: Vectors, second: Vectors) -> Vectors:
    """The cosine similarity of each row of ``first`` with the same row of ``second``."""
    norms = np.linalg.norm(first, axis=1) * np.linalg.norm(second, axis=1)
    return np.asarray((first * second).sum(axis=1) / norms, dtype=np.float32)


def compare_vectors(first: Vectors, second: Vectors) -> dict[str, Any]:
    """How far two encodings of the same usages are apart, row by row."""
    cosines = row_cosines(first, second)
    return {
        "vectors": len(cosines),
        "identical": int((first == second).all(axis=1).sum()),
        "min_cosine": float(cosines.min()),
        "median_cosine": float(np.median(cosines)),
        "max_absolute_difference": float(np.abs(first - second).max()),
        "same": bool(cosines.min() >= SAME_VECTOR_COSINE),
    }


def sample_usages(
    groupings: Mapping[str, Sequence[tuple[str, int]]], size: int, seed: int
) -> list[tuple[str, str]]:
    """A seeded sample of (word, identifier) pairs, in word then identifier order."""
    pairs = sorted((word, identifier) for word, rows in groupings.items() for identifier, _ in rows)
    chosen = np.random.default_rng(seed).choice(
        len(pairs), size=min(size, len(pairs)), replace=False
    )
    return [pairs[index] for index in sorted(chosen)]


def load_store(folder: Path, words: Sequence[str]) -> dict[str, dict[str, Vectors]]:
    """Every word's stored vectors by identifier, as 32-bit floats."""
    stored = {}
    for word in words:
        table = load_vectors(build_word_folder(folder, word))
        rows = table["vector"].to_numpy()
        stored[word] = dict(zip(table["content_key"].to_list(), rows, strict=True))
    return stored


def reencode(
    root: Path, stored: Mapping[str, Mapping[str, Vectors]], sample: Sequence[tuple[str, str]]
) -> dict[str, Any]:
    """Encode the sample again with params.yaml's settings and compare it with the store."""
    settings = EncodeUsagesSettings()
    encoder = XLLexeme(XL_LEXEME_SPEC, settings.batch_size, half=settings.half)
    usages = read_dwug_identified_usages(root)
    again = encoder.encode([usages[word][identifier] for word, identifier in sample])
    # The store keeps 16-bit floats
    again = again.astype(np.float16).astype(np.float32)
    kept = np.vstack([stored[word][identifier] for word, identifier in sample])
    return compare_vectors(kept, again)


def compare_round_u(
    cache: Path,
    periods: Mapping[str, Mapping[int, Vectors]],
    gold: Mapping[str, float],
) -> dict[str, Any]:
    """Round U's own vectors: their agreements, and how close the store's are to them."""
    archive = np.load(cache)
    old = {
        word: {grouping: archive[f"{word}|{grouping}"] for grouping in by_period}
        for word, by_period in periods.items()
    }
    stacked_old = np.vstack([old[word][grouping] for word in sorted(old) for grouping in old[word]])
    stacked_new = np.vstack(
        [periods[word][grouping] for word in sorted(old) for grouping in old[word]]
    )
    return {"agreements": measure_agreements(old, gold)} | compare_vectors(
        stacked_new, stacked_old.astype(np.float32)
    )


def render(record: Mapping[str, Any]) -> str:
    """The check's result as lines."""
    found = record["agreements"]
    lines = [
        f"{record['words']} words, {record['usages']} usages in the store",
        "Agreement with change_graded: "
        + ", ".join(f"{name} {found[name]:.3f} (round U {ROUND_U[name]:.3f})" for name in MEASURES),
        f"Bar on APD and J within {TOLERANCE}: {'met' if record['bar_met'] else 'NOT met'}",
    ]
    if "reencoded" in record:
        again = record["reencoded"]
        lines.append(
            f"Encoded again: {again['vectors']} usages, {again['identical']} identical, "
            f"min cosine {again['min_cosine']:.6f}, "
            f"{'the same' if again['same'] else 'NOT the same'}"
        )
    if "round_u" in record:
        old = record["round_u"]
        lines.append(
            "Round U's vectors: "
            + ", ".join(f"{name} {old['agreements'][name]:.3f}" for name in MEASURES)
            + f"; against the store, min cosine {old['min_cosine']:.6f}, "
            f"median {old['median_cosine']:.6f}"
        )
    return "\n".join(lines)


def main() -> None:
    """Read the store, score the measures, encode a sample again, write and print the result."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="the JSON file to write")
    parser.add_argument("--round-u", type=Path, help="round U's cache of vectors (.npz)")
    parser.add_argument(
        "--reencoded", type=int, default=REENCODED, help="usages to encode again (0: none)"
    )
    options = parser.parse_args()
    catalog = read_catalog()
    release = catalog.dwug_en.path
    root = release / DWUG_EN_FOLDER
    groupings = read_groupings(root)
    gold = dwug_graded_change(root)
    folder = build_encoder_folder(
        catalog.benchmark_vectors.path / release.name,
        XL_LEXEME_SPEC.name,
        XL_LEXEME_SPEC.revision,
    )
    stored = load_store(folder, sorted(groupings))
    periods = {word: split_periods(stored[word], rows) for word, rows in groupings.items()}
    agreements = measure_agreements(periods, gold)
    record: dict[str, Any] = {
        "words": len(stored),
        "usages": sum(len(by_identifier) for by_identifier in stored.values()),
        "agreements": agreements,
        "round_u_reference": ROUND_U,
        "tolerance": TOLERANCE,
        "bar_met": meets_bar(agreements),
    }
    if options.reencoded:
        sample = sample_usages(groupings, options.reencoded, SEED)
        record["reencoded"] = {"seed": SEED} | reencode(root, stored, sample)
    if options.round_u:
        record["round_u"] = compare_round_u(options.round_u, periods, gold)
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    sys.stdout.write(render(record) + "\n")


if __name__ == "__main__":
    main()
