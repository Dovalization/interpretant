"""The DWUG benchmarks (Schlechtweg et al.), read from a release's folder.

A release holds ``data/<word>/uses.csv``, one tab-separated row per usage (its identifier, its
grouping, which is the period, its context and the target's character span in it), and
``stats/opt/stats_groupings.csv``, each word's graded change between the two groupings.
"""

from __future__ import annotations

import csv
from pathlib import Path

from interpretant.embeddings.encoders import Usage


def dwug_usages(root: Path) -> dict[str, dict[int, list[Usage]]]:
    """A DWUG release's usages by word and grouping (period), from ``data/<word>/uses.csv``."""
    usages: dict[str, dict[int, list[Usage]]] = {}
    for path in sorted((root / "data").glob("*/uses.csv")):
        with path.open(encoding="utf-8") as table:
            for row in csv.DictReader(table, delimiter="\t", quoting=csv.QUOTE_NONE):
                start, end = (int(index) for index in row["indexes_target_token"].split(":"))
                usages.setdefault(row["lemma"], {}).setdefault(int(row["grouping"]), []).append(
                    Usage(row["context"], start, end)
                )
    return usages


def dwug_graded_change(root: Path) -> dict[str, float]:
    """A DWUG release's graded change score per word, from ``stats/opt/stats_groupings.csv``."""
    with (root / "stats" / "opt" / "stats_groupings.csv").open(encoding="utf-8") as table:
        return {
            row["lemma"]: float(row["change_graded"])
            for row in csv.DictReader(table, delimiter="\t")
        }
