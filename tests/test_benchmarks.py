"""The DWUG readers on a synthetic release (``evaluation.benchmarks``)."""

from __future__ import annotations

from pathlib import Path

from interpretant.evaluation.benchmarks import dwug_graded_change, dwug_usages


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
