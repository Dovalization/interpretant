"""The DWUG readers on a synthetic release (``evaluation.benchmarks``)."""

from __future__ import annotations

from pathlib import Path

import pytest

from interpretant.embeddings.encoders import Usage
from interpretant.evaluation.benchmarks import (
    dwug_graded_change,
    dwug_usages,
    read_dwug_clusters,
    read_dwug_groupings,
    read_dwug_identified_usages,
    read_dwug_judgments,
)
from tests.dwug_release import write_dwug_release


def test_dwug_readers_take_usages_by_period_and_the_graded_change(tmp_path: Path) -> None:
    (tmp_path / "data" / "fox_nn").mkdir(parents=True)
    (tmp_path / "stats" / "opt").mkdir(parents=True)
    header = "lemma\tgrouping\tcontext\tindexes_target_token\n"
    rows = 'fox_nn\t1\tthe "quick" fox\t12:15\nfox_nn\t2\ta fox ran\t2:5\n'
    (tmp_path / "data" / "fox_nn" / "uses.csv").write_text(header + rows, encoding="utf-8")
    (tmp_path / "stats" / "opt" / "stats_groupings.csv").write_text(
        "lemma\tgrouping\tchange_graded\nfox_nn\t1_2\t0.25\n", encoding="utf-8"
    )

    usages = dwug_usages(tmp_path)

    assert {
        period: [u.text[u.start : u.end] for u in us] for period, us in usages["fox_nn"].items()
    } == {
        1: ["fox"],
        2: ["fox"],
    }
    assert dwug_graded_change(tmp_path) == {"fox_nn": 0.25}


def write_uses(root: Path, rows: list[str]) -> None:
    (root / "data" / "fox_nn").mkdir(parents=True)
    header = "lemma\tgrouping\tidentifier\tcontext\tindexes_target_token\n"
    (root / "data" / "fox_nn" / "uses.csv").write_text(
        header + "\n".join(rows) + "\n", encoding="utf-8"
    )


def test_the_identified_usages_are_keyed_by_dwugs_identifier(tmp_path: Path) -> None:
    write_uses(tmp_path, ["fox_nn\t1\tfox-a\tthe fox\t4:7", "fox_nn\t2\tfox-b\ta fox ran\t2:5"])

    usages = read_dwug_identified_usages(tmp_path)

    assert usages == {
        "fox_nn": {"fox-a": Usage("the fox", 4, 7), "fox-b": Usage("a fox ran", 2, 5)}
    }


def test_an_identifier_given_twice_is_refused(tmp_path: Path) -> None:
    write_uses(tmp_path, ["fox_nn\t1\tfox-a\tthe fox\t4:7", "fox_nn\t2\tfox-a\ta fox ran\t2:5"])

    with pytest.raises(ValueError, match="the identifier 'fox-a' appears twice"):
        read_dwug_identified_usages(tmp_path)


def test_dwug_readers_take_periods_clusters_and_mean_judgments(tmp_path: Path) -> None:
    vectors = write_dwug_release(tmp_path, {"fox_nn": {0: (2, 1), 1: (1, 2), -1: (1, 0)}})

    groupings = read_dwug_groupings(tmp_path)["fox_nn"]
    clusters = read_dwug_clusters(tmp_path)["fox_nn"]
    judgments = read_dwug_judgments(tmp_path)["fox_nn"]

    assert set(groupings) == set(clusters) == set(vectors["fox_nn"])
    assert sorted(groupings.values()) == [1, 1, 1, 1, 2, 2, 2]
    assert sorted(clusters.values()) == [-1, 0, 0, 0, 1, 1, 1]
    assert set(judgments.values()) <= {1.0, 4.0}
    assert all(first < second for first, second in judgments)
    # The one "cannot decide" judgment, between the first and the last usage, is left out
    identifiers = list(groupings)
    assert tuple(sorted((identifiers[0], identifiers[-1]))) not in judgments
