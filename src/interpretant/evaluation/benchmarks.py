"""The DWUG benchmarks (Schlechtweg et al.), read from a release's folder.

A release holds ``data/<word>/uses.csv``, one tab-separated row per usage (its identifier, its
grouping, which is the period, its context and the target's character span in it);
``data/<word>/judgments.csv``, the human judgments of pairs of usages (1, unrelated, to 4,
identical; 0, cannot decide); ``clusters/opt/<word>.csv``, each usage's sense cluster (-1 for
DWUG's noise); and ``stats/opt/stats_groupings.csv``, each word's graded change between the two
groupings.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

from interpretant.embeddings.encoders import Usage


def dwug_usages(root: Path) -> dict[str, dict[int, list[Usage]]]:
    """A DWUG release's usages by word and grouping (period), from ``data/<word>/uses.csv``."""
    usages: dict[str, dict[int, list[Usage]]] = {}
    for row in _read_uses(root):
        usages.setdefault(row["lemma"], {}).setdefault(int(row["grouping"]), []).append(
            _build_usage(row)
        )
    return usages


def read_dwug_identified_usages(root: Path) -> dict[str, dict[str, Usage]]:
    """A DWUG release's usages by word and by DWUG's own usage identifier.

    Raises:
        ValueError: if a word has two usages under one identifier.
    """
    usages: dict[str, dict[str, Usage]] = {}
    for row in _read_uses(root):
        by_identifier = usages.setdefault(row["lemma"], {})
        if row["identifier"] in by_identifier:
            raise ValueError(f"{row['lemma']}: the identifier {row['identifier']!r} appears twice")
        by_identifier[row["identifier"]] = _build_usage(row)
    return usages


def dwug_graded_change(root: Path) -> dict[str, float]:
    """A DWUG release's graded change score per word, from ``stats/opt/stats_groupings.csv``."""
    with (root / "stats" / "opt" / "stats_groupings.csv").open(encoding="utf-8") as table:
        return {
            row["lemma"]: float(row["change_graded"])
            for row in csv.DictReader(table, delimiter="\t")
        }


def read_dwug_groupings(root: Path) -> dict[str, dict[str, int]]:
    """Each word's usage identifiers with their grouping (period), in the release's row order."""
    groupings: dict[str, dict[str, int]] = {}
    for row in _read_uses(root):
        groupings.setdefault(row["lemma"], {})[row["identifier"]] = int(row["grouping"])
    return groupings


def read_dwug_clusters(root: Path) -> dict[str, dict[str, int]]:
    """Each word's sense cluster by usage identifier, from ``clusters/opt/<word>.csv``.

    DWUG's noise, usages its clustering left out, has cluster -1.
    """
    clusters: dict[str, dict[str, int]] = {}
    for path in sorted((root / "clusters" / "opt").glob("*.csv")):
        with path.open(encoding="utf-8") as table:
            clusters[path.stem] = {
                row["identifier"]: int(row["cluster"])
                for row in csv.DictReader(table, delimiter="\t", quoting=csv.QUOTE_NONE)
            }
    return clusters


def read_dwug_judgments(root: Path) -> dict[str, dict[tuple[str, str], float]]:
    """Each word's mean human judgment by pair of usages, the pair's identifiers in sorted order.

    Each pair's judgments are averaged over its annotators; "cannot decide" (0) is left out, so a
    pair judged only that way is absent.
    """
    judgments: dict[str, dict[tuple[str, str], list[float]]] = defaultdict(dict)
    for path in sorted((root / "data").glob("*/judgments.csv")):
        with path.open(encoding="utf-8") as table:
            for row in csv.DictReader(table, delimiter="\t", quoting=csv.QUOTE_NONE):
                value = float(row["judgment"])
                if value == 0:
                    continue
                first, second = sorted((row["identifier1"], row["identifier2"]))
                judgments[row["lemma"]].setdefault((first, second), []).append(value)
    return {
        word: {pair: sum(values) / len(values) for pair, values in pairs.items()}
        for word, pairs in judgments.items()
    }


def _read_uses(root: Path) -> Iterator[dict[str, str]]:
    for path in sorted((root / "data").glob("*/uses.csv")):
        with path.open(encoding="utf-8") as table:
            yield from csv.DictReader(table, delimiter="\t", quoting=csv.QUOTE_NONE)


def _build_usage(row: dict[str, str]) -> Usage:
    start, end = (int(index) for index in row["indexes_target_token"].split(":"))
    return Usage(row["context"], start, end)
