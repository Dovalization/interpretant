"""A small synthetic DWUG release with vectors drawn per sense, for step I3's tests.

Each word has sense clusters with a count of usages in each period; a usage's vector is its
sense's centre plus noise, so a change in sense shares between the periods is a real change in the
vectors. The release is written as DWUG lays one out (uses, judgments, clusters, graded change).
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import pairwise
from pathlib import Path

import numpy as np

DIMENSIONS = 12
USES_HEADER = "lemma\tpos\tdate\tgrouping\tidentifier\tdescription\tcontext\tindexes_target_token"
JUDGMENTS_HEADER = "identifier1\tidentifier2\tannotator\tjudgment\tcomment\tlemma\tround"

# Sense cluster -> usages in period 1 and period 2
WordSenses = Mapping[int, tuple[int, int]]


def write_dwug_release(
    root: Path, senses_by_word: Mapping[str, WordSenses], *, seed: int = 0
) -> dict[str, dict[str, np.ndarray]]:
    """Write the release under ``root`` and return each word's vectors by usage identifier.

    A word's graded change is the total variation between its two periods' sense shares. Every
    pair of consecutive usages is judged twice: 4 within a sense, 1 across, and one "cannot
    decide" (0) per word.
    """
    rng = np.random.default_rng(seed)
    (root / "stats" / "opt").mkdir(parents=True)
    (root / "clusters" / "opt").mkdir(parents=True)
    vectors: dict[str, dict[str, np.ndarray]] = {}
    gold_rows = ["lemma\tgrouping\tchange_graded"]
    for word, senses in senses_by_word.items():
        folder = root / "data" / word
        folder.mkdir(parents=True)
        centres = rng.normal(0, 1, (max(senses) + 2, DIMENSIONS))
        uses, clusters, by_identifier = [USES_HEADER], ["identifier\tcluster"], {}
        cluster_of = {}
        for period in (1, 2):
            for cluster, counts in sorted(senses.items()):
                for index in range(counts[period - 1]):
                    identifier = f"{word}-{period}-{cluster}-{index}"
                    lemma = word.split("_")[0]
                    span = f"2:{2 + len(lemma)}"
                    uses.append(
                        f"{word}\tNN\t1850\t{period}\t{identifier}\t-\ta {lemma} here\t{span}"
                    )
                    clusters.append(f"{identifier}\t{cluster}")
                    cluster_of[identifier] = cluster
                    centre = centres[cluster if cluster >= 0 else -1]
                    by_identifier[identifier] = (centre + rng.normal(0, 0.4, DIMENSIONS)).astype(
                        np.float32
                    )
        (folder / "uses.csv").write_text("\n".join(uses) + "\n", encoding="utf-8")
        (root / "clusters" / "opt" / f"{word}.csv").write_text(
            "\n".join(clusters) + "\n", encoding="utf-8"
        )
        identifiers = list(cluster_of)
        judgments = [JUDGMENTS_HEADER]
        for first, second in pairwise(identifiers):
            value = 4 if cluster_of[first] == cluster_of[second] else 1
            judgments.extend(
                f"{first}\t{second}\t{annotator}\t{value}\t-\t{word}\t1"
                for annotator in ("one", "two")
            )
        judgments.append(f"{identifiers[0]}\t{identifiers[-1]}\tthree\t0\t-\t{word}\t1")
        (folder / "judgments.csv").write_text("\n".join(judgments) + "\n", encoding="utf-8")
        gold_rows.append(f"{word}\t1_2\t{_total_variation(senses):.4f}")
        vectors[word] = by_identifier
    (root / "stats" / "opt" / "stats_groupings.csv").write_text(
        "\n".join(gold_rows) + "\n", encoding="utf-8"
    )
    return vectors


def _total_variation(senses: WordSenses) -> float:
    first = np.array([counts[0] for _, counts in sorted(senses.items())], dtype=float)
    second = np.array([counts[1] for _, counts in sorted(senses.items())], dtype=float)
    return float(np.abs(first / first.sum() - second / second.sum()).sum() / 2)
