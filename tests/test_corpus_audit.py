"""The corpus audit (`review/corpus_audit.py`, `pipelines/audit_corpus.py`): its measures and bar.

The measures run on small hand-built tables: works with a journal (or none), kept regular works
with their fields and decade, and pooled usages. The stage runs end to end on the junk gate's
synthetic records, with *network* held out under its sealed name.
"""

from __future__ import annotations

import json
import math
import shutil
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest

from interpretant.catalog.comparisons import COLUMNS, Comparison
from interpretant.catalog.config import CatalogConfig, read_catalog
from interpretant.catalog.corpus_audit_tables import (
    AUDIT_COMPARISONS_COLUMNS,
    AUDIT_DOWNLOADS_COLUMNS,
    AUDIT_PERIODS_COLUMNS,
    AUDIT_TABLES,
    load_coverage_counts,
    save_coverage_counts,
)
from interpretant.catalog.junk_gate_tables import save_junk_exclusions, save_junk_exclusions_topup
from interpretant.catalog.metadata import append_work_metadata
from interpretant.catalog.raw import RawCell
from interpretant.catalog.usage_damage import USAGE_DAMAGE_SCORES_COLUMNS, save_usage_damage_scores
from interpretant.corpus.work_metadata import AUDIT_METADATA_SCHEMA, build_audit_works
from interpretant.pipelines.audit_corpus import audit_corpus
from interpretant.pipelines.params import AuditCorpusSettings, CorpusSelection
from interpretant.review.corpus_audit import (
    NEW_SAMPLE,
    RECUT,
    AuditThresholds,
    build_audit_usages,
    build_comparison_tables,
    build_download_audit,
    compute_divergence_bits,
    compute_home_fields,
    compute_journal_cells,
    render_audit_page,
    summarize_audit,
)
from tests.junk_gate_records import (
    SEALED,
    SyntheticRecord,
    work_id,
    write_download,
    write_records,
    write_words,
)
from tests.metadata_records import metadata_record, read_records

REPOSITORY = Path(__file__).resolve().parents[1]
THRESHOLDS = AuditThresholds(
    development_minimum=500,
    held_out_minimum=50,
    development_to_keep=8,
    held_out_to_keep=18,
    home_share=0.25,
    at_home_flag=0.15,
    abstract_share_flag=0.20,
    score_threshold=0.9,
)
FIELDS = ("ai", "psychology")
WORK_COLUMNS = pl.Schema(
    {
        "work_id": pl.String(),
        "journal": pl.String(),
        "publisher": pl.String(),
        "is_open_access": pl.Boolean(),
        "topic_score": pl.Float64(),
        "openalex_type": pl.String(),
    }
)
POOL_USAGE_SCHEMA = pl.Schema(
    {
        "work_id": pl.String(),
        "word": pl.String(),
        "content_key": pl.String(),
        "source": pl.String(),
        "fields": pl.List(pl.String()),
        "decade": pl.Int64(),
        "year": pl.Int64(),
        "ocr_heavy": pl.Boolean(),
    }
)
NO_COVERAGE = pl.DataFrame(schema=AUDIT_TABLES["coverage"])
REGULAR_COLUMNS = pl.Schema(
    {
        "work_id": pl.String(),
        "year": pl.Int64(),
        "decade": pl.Int64(),
        "fields": pl.List(pl.String()),
    }
)


def comparison(
    target: str = "attention",
    field: str = "ai",
    *,
    early: int | str = 2010,
    late: int | str = 2020,
    purpose: str = "documented_change",
) -> Comparison:
    early_last = int(str(early).rpartition("-")[2])
    name = SEALED if purpose.startswith("held_out") else target
    return Comparison(
        comparison=f"{name}-{field}-{early_last}",
        target=target,
        field=field,
        early=early,
        late=late,
        n=50 if purpose.startswith("held_out") else 500,
        purpose=purpose,
        evidence="a source",
    )


def works_table(journals: dict[int, str | None], **columns: dict[int, Any]) -> pl.DataFrame:
    """Works by number with their journal; other columns by number, null when not given."""
    rows = [
        {"work_id": work_id(number), "journal": journal}
        | {name: values.get(number) for name, values in columns.items()}
        for number, journal in journals.items()
    ]
    return pl.DataFrame(rows, schema=WORK_COLUMNS)


def regular_table(rows: Sequence[tuple[int, int, Sequence[str]]]) -> pl.DataFrame:
    """Kept regular works as (number, year, fields)."""
    return pl.DataFrame(
        [(work_id(number), year, year - year % 10, list(fields)) for number, year, fields in rows],
        schema=REGULAR_COLUMNS,
        orient="row",
    )


def usages_table(
    rows: Sequence[tuple[int, int, Sequence[str]]], word: str = "attention"
) -> pl.DataFrame:
    """Pooled usages of ``word`` as (number, year, fields), none OCR-heavy."""
    usages = pl.DataFrame(
        [
            (work_id(number), word, f"key{number}", "regular", list(fields), year - year % 10, year)
            for number, year, fields in rows
        ],
        schema=POOL_USAGE_SCHEMA.names()[:-1],
        orient="row",
    ).with_columns(pl.lit(value=False).alias("ocr_heavy"))
    return usages.cast(POOL_USAGE_SCHEMA)


def measure(
    comparisons: Sequence[Comparison],
    usages: pl.DataFrame,
    regular: pl.DataFrame,
    works: pl.DataFrame,
    coverage: pl.DataFrame = NO_COVERAGE,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    home_fields = compute_home_fields(regular, works, home_share=THRESHOLDS.home_share)
    return build_comparison_tables(
        comparisons,
        build_audit_usages(usages, works, home_fields),
        compute_journal_cells(regular, works),
        coverage,
        fields=FIELDS,
        thresholds=THRESHOLDS,
    )


def test_the_recut_pool_keeps_the_usages_of_journals_present_in_both_periods() -> None:
    # Journal A is in both decades' regular samples, B in the 2010s only, C in the 2020s only
    regular = regular_table([(1, 2012, ["ai"]), (2, 2013, ["ai"]), (3, 2024, ["ai"])])
    usage_journals: dict[int, str | None] = {11: "A", 12: "A", 13: "B", 14: None, 21: "A", 22: "C"}
    works = works_table({1: "A", 2: "B", 3: "A", 4: "C"} | usage_journals)
    # C has a regular work only in psychology's 2020s, which an AI comparison does not see
    regular = pl.concat([regular, regular_table([(4, 2025, ["psychology"])])])
    usages = usages_table(
        [(number, 2015, ["ai"]) for number in (11, 12, 13, 14)]
        + [(number, 2025, ["ai"]) for number in (21, 22)]
    )

    periods, comparisons = measure([comparison()], usages, regular, works)

    assert periods.schema == AUDIT_PERIODS_COLUMNS
    assert periods.select("period", "pool", "journals", "recut_pool").rows() == [
        ("early", 4, 2, 2),
        ("late", 2, 2, 1),
    ]
    assert periods["no_journal_share"].to_list() == [0.25, 0.0]
    assert comparisons.schema == AUDIT_COMPARISONS_COLUMNS
    assert comparisons.select("early_recut_pool", "late_recut_pool").row(0) == (2, 1)


def test_the_five_largest_journals_share_and_the_open_access_and_score_shares() -> None:
    journals = {number: f"J{number % 6}" for number in range(1, 13)}
    works = works_table(
        journals,
        is_open_access={number: number <= 3 for number in range(1, 13)},
        topic_score={number: 0.5 if number <= 7 else 0.95 for number in range(1, 13)},
    )
    regular = regular_table([(number, 2012, ["ai"]) for number in range(1, 13)])
    usages = usages_table([(number, 2015, ["ai"]) for number in range(1, 13)])

    periods, _ = measure([comparison()], usages, regular, works)

    early = periods.row(0, named=True)
    # Six journals of two usages each: the five largest hold 10 of 12
    assert early["journals"] == 6
    assert early["top_five_share"] == pytest.approx(10 / 12)
    assert early["open_access_share"] == pytest.approx(3 / 12)
    # Seven scores of 0.5 under the threshold, five of 0.95 over it
    assert early["low_score_share"] == pytest.approx(7 / 12)
    assert early["median_topic_score"] == pytest.approx(0.5)


def test_home_fields_are_those_a_quarter_of_a_journals_regular_works_list() -> None:
    # Journal A: four of five works list AI and one psychology (a fifth, under a quarter)
    regular = regular_table(
        [(number, 2012, ["ai"]) for number in range(1, 5)] + [(5, 2012, ["psychology"])]
    )
    works = works_table(dict.fromkeys(range(1, 6), "A"))

    home_fields = compute_home_fields(regular, works, home_share=0.25)

    assert home_fields.rows() == [("A", "ai")]
    # At a fifth, psychology is a home field too
    assert compute_home_fields(regular, works, home_share=0.2).rows() == [
        ("A", "ai"),
        ("A", "psychology"),
    ]


def test_the_share_at_home_counts_usages_with_a_journal_in_its_home_field() -> None:
    regular = regular_table(
        [(number, 2012, ["ai"]) for number in range(1, 5)]
        + [(5, 2012, ["psychology"]), (6, 2022, ["psychology"]), (7, 2022, ["ai"])]
    )
    # A is AI's journal; P psychology's, with one AI work out of two (a half: home to both)
    works = works_table(
        {1: "A", 2: "A", 3: "A", 4: "A", 5: "A", 6: "P", 7: "P", 11: "A", 12: None, 21: "P"}
    )
    usages = usages_table([(11, 2015, ["ai"]), (12, 2015, ["ai"]), (21, 2025, ["psychology"])])
    psychology = comparison("attention", "psychology")

    periods, comparisons = measure([comparison(), psychology], usages, regular, works)

    shares = dict(
        zip(
            periods["comparison"] + "/" + periods["period"],
            periods["at_home_share"],
            strict=True,
        )
    )
    # The usage with no journal is outside the share; A is at home in AI, not in psychology
    assert shares["attention-ai-2010/early"] == 1.0
    assert shares["attention-ai-2010/late"] is None
    assert shares["attention-psychology-2010/late"] == 1.0
    assert comparisons["at_home_difference"].to_list() == [None, None]


def test_a_change_in_the_share_at_home_above_15_points_is_flagged() -> None:
    # A is at home in AI, B (all psychology) is not
    regular = regular_table(
        [(1, 2012, ["ai"]), (2, 2012, ["psychology"]), (3, 2022, ["ai"]), (4, 2022, ["psychology"])]
    )
    journals = {1: "A", 2: "B", 3: "A", 4: "B"}
    # Early: 10 usages from A; late: 8 from A and 2 from B (a fall of 20 points)
    journals |= {10 + number: "A" for number in range(10)}
    journals |= {30 + number: "A" if number < 8 else "B" for number in range(10)}
    works = works_table(journals)
    usages = usages_table(
        [(10 + number, 2015, ["ai"]) for number in range(10)]
        + [(30 + number, 2025, ["ai"]) for number in range(10)]
    )

    _, comparisons = measure([comparison()], usages, regular, works)

    row = comparisons.row(0, named=True)
    assert row["at_home_difference"] == pytest.approx(-0.2)
    assert row["is_flagged_at_home"]


def test_the_divergence_is_0_for_identical_mixes_and_1_bit_for_disjoint_ones() -> None:
    assert compute_divergence_bits({"A": 3, "B": 1}, {"A": 6, "B": 2}) == pytest.approx(0.0)
    assert compute_divergence_bits({"A": 3, "B": 1}, {"C": 2}) == pytest.approx(1.0)
    # Half the mass shared: H(1/4, 1/4, 1/2) less the mixes' mean entropy, 1.5 - 1 bits
    assert compute_divergence_bits({"A": 1, "B": 1}, {"B": 1, "C": 1}) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="no counts"):
        compute_divergence_bits({}, {"A": 1})


def test_the_comparison_divergences_are_between_the_periods_mixes() -> None:
    regular = regular_table([(1, 2012, ["ai"]), (2, 2022, ["ai"])])
    works = works_table({1: "A", 2: "B", 11: "A", 21: "B"}, publisher={11: "Press", 21: "Press"})
    usages = usages_table([(11, 2015, ["ai"]), (21, 2025, ["ai"])])

    _, comparisons = measure([comparison()], usages, regular, works)

    row = comparisons.row(0, named=True)
    assert row["journal_divergence_bits"] == pytest.approx(1.0)
    assert row["publisher_divergence_bits"] == pytest.approx(0.0)


def large_pool(early: int, late: int, *, word: str = "attention") -> SimpleNamespace:
    """``early`` usages of ``word`` in AI's 2010s and ``late`` in its 2020s, from a journal in
    both periods' regular samples."""
    regular = regular_table([(1, 2012, ["ai"]), (2, 2022, ["ai"])])
    numbers = {"early": range(10, 10 + early), "late": range(5000, 5000 + late)}
    works = works_table(
        {1: "A", 2: "A"} | {number: "A" for rows in numbers.values() for number in rows}
    )
    usages = usages_table(
        [(number, 2015, ["ai"]) for number in numbers["early"]]
        + [(number, 2025, ["ai"]) for number in numbers["late"]],
        word,
    )
    return SimpleNamespace(usages=usages, regular=regular, works=works)


@pytest.mark.parametrize(("early", "keeps"), [(499, False), (500, True)])
def test_a_development_comparison_keeps_its_sample_from_500_recut_usages_in_both_periods(
    early: int, *, keeps: bool
) -> None:
    pool = large_pool(early, 800)

    _, comparisons = measure([comparison()], pool.usages, pool.regular, pool.works)

    row = comparisons.row(0, named=True)
    assert (row["early_recut_pool"], row["late_recut_pool"]) == (early, 800)
    assert row["is_measurable"]
    assert row["keeps_sample"] is keeps


@pytest.mark.parametrize(("late", "keeps"), [(49, False), (50, True)])
def test_a_held_out_change_keeps_its_sample_from_50_recut_usages_in_both_periods(
    late: int, *, keeps: bool
) -> None:
    pool = large_pool(120, late, word="network")
    held_out = comparison("network", "all", purpose="held_out_change")

    _, comparisons = measure([held_out], pool.usages, pool.regular, pool.works)

    row = comparisons.row(0, named=True)
    assert row["comparison"] == f"{SEALED}-all-2010"
    assert row["late_recut_pool"] == late
    assert row["keeps_sample"] is keeps
    # Under the floor in a period, it is not measurable at all
    assert row["is_measurable"] is keeps


def test_a_held_out_change_over_the_floor_but_short_after_the_recut_is_measurable() -> None:
    pool = large_pool(120, 80, word="network")
    # 40 of the late usages come from a journal with no regular work in the 2010s
    works = pool.works.with_columns(
        pl.when(pl.col("work_id").is_in([work_id(number) for number in range(5000, 5040)]))
        .then(pl.lit("Z"))
        .otherwise(pl.col("journal"))
        .alias("journal")
    )
    held_out = comparison("network", "all", purpose="held_out_change")

    _, comparisons = measure([held_out], pool.usages, pool.regular, works)

    row = comparisons.row(0, named=True)
    assert (row["late_pool"], row["late_recut_pool"]) == (80, 40)
    assert row["is_measurable"]
    assert not row["keeps_sample"]


def test_a_comparison_over_all_fields_counts_each_usage_once_and_every_fields_journals() -> None:
    # Journal P has regular works in psychology only, in both decades
    regular = regular_table([(1, 2012, ["psychology"]), (2, 2022, ["psychology"])])
    works = works_table({1: "P", 2: "P", 11: "P", 12: "P", 21: "P"})
    # Work 11 was sampled for AI and psychology: one usage, counted once over all fields
    usages = usages_table(
        [(11, 2015, ["ai", "psychology"]), (12, 2016, ["psychology"]), (21, 2025, ["ai"])],
        "network",
    )
    held_out = comparison("network", "all", purpose="held_out_change")
    ai = comparison("network", "ai", purpose="held_out_change")

    periods, _ = measure([held_out, ai], usages, regular, works)

    rows = periods.select("comparison", "period", "pool", "recut_pool", "at_home_share").rows()
    assert rows == [
        (f"{SEALED}-all-2010", "early", 2, 2, 1.0),
        (f"{SEALED}-all-2010", "late", 1, 1, 0.0),
        # In AI alone, P has no regular work: nothing is re-cut, and P is not at home
        (f"{SEALED}-ai-2010", "early", 1, 0, 0.0),
        (f"{SEALED}-ai-2010", "late", 1, 0, 0.0),
    ]


def test_the_abstract_share_comes_from_the_coverage_counts_of_the_periods_cells() -> None:
    pool = large_pool(10, 10)
    coverage = pl.DataFrame(
        [
            (field, decade, measure, "all", "", count, "2026-12-01")
            for field in FIELDS
            for decade, (works, with_abstract) in {2010: (100, 80), 2020: (100, 50)}.items()
            for measure, count in (("works", works), ("with_abstract", with_abstract))
        ],
        schema=AUDIT_TABLES["coverage"],
        orient="row",
    )

    periods, comparisons = measure([comparison()], pool.usages, pool.regular, pool.works, coverage)

    assert periods["abstract_share"].to_list() == [0.8, 0.5]
    row = comparisons.row(0, named=True)
    assert row["abstract_share_difference"] == pytest.approx(-0.3)
    assert row["is_flagged_abstract_share"]
    # With no coverage counts the share is not known
    periods, _ = measure([comparison()], pool.usages, pool.regular, pool.works)
    assert periods["abstract_share"].to_list() == [None, None]


def comparison_rows(
    purpose: str, kept: int, total: int, *, measurable: int
) -> list[dict[str, Any]]:
    return [
        {
            "comparison": f"{purpose}-{index}",
            "purpose": purpose,
            "field": "all",
            "is_measurable": index < measurable,
            "keeps_sample": index < kept,
            "is_flagged_at_home": False,
            "is_flagged_abstract_share": False,
        }
        for index in range(total)
    ]


def summary_of(development_kept: int, held_out_kept: int) -> dict[str, Any]:
    rows = (
        comparison_rows("documented_change", development_kept, 10, measurable=10)
        + comparison_rows("held_out_change", held_out_kept, 24, measurable=21)
        + comparison_rows("held_out_stable", 3, 5, measurable=4)
    )
    table = pl.DataFrame(rows).with_columns(
        pl.lit(None, dtype=pl.Int64()).alias(name)
        for name in ("early_pool", "late_pool", "early_recut_pool", "late_recut_pool")
    )
    table = table.with_columns(
        pl.lit(None, dtype=pl.Float64()).alias(name)
        for name, dtype in AUDIT_COMPARISONS_COLUMNS.items()
        if dtype == pl.Float64()
    ).select(AUDIT_COMPARISONS_COLUMNS.names())
    downloads = pl.DataFrame(schema=AUDIT_DOWNLOADS_COLUMNS)
    return summarize_audit(table.cast(AUDIT_COMPARISONS_COLUMNS), downloads, thresholds=THRESHOLDS)


@pytest.mark.parametrize(
    ("development_kept", "held_out_kept", "verdict"),
    [(7, 18, NEW_SAMPLE), (8, 18, RECUT), (8, 17, NEW_SAMPLE), (10, 21, RECUT)],
)
def test_track_b_recuts_the_corpus_from_8_development_and_18_held_out_comparisons(
    development_kept: int, held_out_kept: int, verdict: str
) -> None:
    summary = summary_of(development_kept, held_out_kept)

    assert summary["verdict"] == verdict
    assert summary["development"]["kept"] == development_kept
    assert summary["held_out_change"]["measurable"] == 21
    assert summary["held_out_change"]["kept"] == held_out_kept
    # Held-out stable words are counted, outside the bar
    assert summary["held_out_stable"] == {
        "comparisons": 5,
        "measurable": 4,
        "kept": 3,
        "kept_comparisons": ["held_out_stable-0", "held_out_stable-1", "held_out_stable-2"],
    }


def test_a_download_is_set_against_the_regular_cell_of_its_field_and_decade() -> None:
    # The regular AI cell of the 2010s: journal A in its first half, B in its second
    regular = regular_table(
        [
            (1, 2011, ["ai"]),
            (2, 2012, ["ai"]),
            (3, 2016, ["ai"]),
            (4, 2017, ["ai", "psychology"]),
            (9, 2015, ["psychology"]),
        ]
    )
    download = pl.DataFrame(
        [("attention", "ai", 2010, work_id(number), year) for number, year in [(4, 2017)]]
        + [("attention", "ai", 2010, work_id(number), 2019) for number in (21, 22, 23)],
        schema={
            "token": pl.String(),
            "field": pl.String(),
            "decade": pl.Int64(),
            "work_id": pl.String(),
            "year": pl.Int64(),
        },
        orient="row",
    )
    works = works_table(
        {1: "A", 2: "A", 3: "B", 4: "B", 9: "C", 21: "C", 22: "C", 23: None},
        openalex_type=dict.fromkeys((1, 2, 3, 4, 9, 21, 22), "article") | {23: "review"},
    )
    home_fields = compute_home_fields(regular, works, home_share=0.25)

    audit = build_download_audit(download, regular, works, home_fields)

    assert audit.downloads.schema == AUDIT_DOWNLOADS_COLUMNS
    row = audit.downloads.row(0, named=True)
    assert (row["download_works"], row["regular_works"], row["shared_works"]) == (4, 4, 1)
    # Download: B once, C twice; regular: A twice, B twice
    expected = compute_divergence_bits({"B": 1, "C": 2}, {"A": 2, "B": 2})
    assert row["journal_divergence_bits"] == pytest.approx(expected)
    # The regular cell's halves share no journal
    assert row["reference_divergence_bits"] == pytest.approx(1.0)
    assert not row["is_flagged"]
    # C is psychology's journal: of the download's three works with a journal, one is at home
    assert row["download_at_home_share"] == pytest.approx(1 / 3)
    assert row["regular_at_home_share"] == 1.0
    years = audit.years.select("year", "download_works", "regular_works").rows()
    assert years == [(2011, 0, 1), (2012, 0, 1), (2016, 0, 1), (2017, 1, 1), (2019, 3, 0)]
    types = audit.types.select("document_type", "download_works", "regular_works").rows()
    assert types == [("article", 3, 4), ("review", 1, 0)]


def test_a_download_diverging_more_than_its_cells_halves_is_flagged() -> None:
    regular = regular_table([(number, 2011 + number % 9, ["ai"]) for number in range(1, 19)])
    download = pl.DataFrame(
        {
            "token": ["attention"] * 3,
            "field": ["ai"] * 3,
            "decade": [2010] * 3,
            "work_id": [work_id(number) for number in (31, 32, 33)],
            "year": [2015] * 3,
        }
    )
    works = works_table(dict.fromkeys(range(1, 19), "A") | {31: "D", 32: "D", 33: "D"})

    audit = build_download_audit(
        download, regular, works, compute_home_fields(regular, works, home_share=0.25)
    )

    row = audit.downloads.row(0, named=True)
    assert row["reference_divergence_bits"] == pytest.approx(0.0)
    assert row["journal_divergence_bits"] == pytest.approx(1.0)
    assert row["is_flagged"]


def test_a_works_journal_is_its_issn_l_else_its_source_name_else_none() -> None:
    records = [
        metadata_record(
            1, issn_l="1234-5678", publisher="Press", is_open_access=True, topic_score=0.97
        ),
        metadata_record(2),
        metadata_record(3, source_type=None),
        metadata_record(1, issn_l="9999-9999"),
    ]

    works = build_audit_works(read_records(records, AUDIT_METADATA_SCHEMA))

    assert works.rows() == [
        (work_id(1), "1234-5678", "Press", True, 0.97, None),
        (work_id(2), "A source", None, None, None, None),
        (work_id(3), None, None, None, None, None),
    ]


# The stage, end to end: records 1 to 40 in the 1990s and 41 to 60 in 2005, every fifth holding
# the held-out word; a download of *attention* in the 1990s (records 101 to 110 and a copy of 2).
NUMBERS = range(1, 61)
DOWNLOADED = range(101, 111)
CORPUS = CorpusSelection(fields=FIELDS, decades=(1990, 2000))
SETTINGS = AuditCorpusSettings(**vars(THRESHOLDS))
CHANGE = comparison(early=1990, late=2000)
HELD_OUT = comparison("network", "all", early=1990, late=2000, purpose="held_out_change")


def year_of(number: int) -> int:
    return 1990 + number % 10 if number <= 40 else 2005


def stage_metadata(number: int) -> dict[str, Any]:
    return metadata_record(
        number,
        issn_l=f"0000-000{number % 3}",
        publisher=f"Press {number % 2}",
        is_open_access=number % 4 == 0,
        topic_score=0.8 if number % 5 == 0 else 0.95,
    )


def write_comparison(path: Path, row: Comparison) -> None:
    cells = "\t".join(str(getattr(row, column)) for column in COLUMNS)
    path.write_text("\t".join(COLUMNS) + "\n" + cells + "\n", encoding="utf-8")


def coverage_count(field: str, decade: int, measure: str, count: int) -> dict[str, Any]:
    return {
        "field": field,
        "decade": decade,
        "measure": measure,
        "group": "all",
        "key": "",
        "count": count,
        "fetched": "2026-12-01",
    }


@pytest.fixture
def stage_catalog(tmp_path: Path) -> CatalogConfig:
    shutil.copy(REPOSITORY / "catalog.yaml", tmp_path / "catalog.yaml")
    catalog = read_catalog(tmp_path / "catalog.yaml")
    write_words(catalog)
    write_comparison(catalog.comparisons.path, CHANGE)
    write_comparison(catalog.held_out_comparisons.path, HELD_OUT)
    records = [
        SyntheticRecord(number, year_of(number), is_junk=False, has_network=number % 5 == 0)
        for number in NUMBERS
    ]
    usages = write_records(catalog, records)
    downloaded = [
        SyntheticRecord(number, 1995, is_junk=False, has_network=False)
        for number in [2, *DOWNLOADED]
    ]
    download_usages = write_download(catalog, downloaded, part="ai_1990.attention", scored=())
    # Record 2's download usage is its regular usage, scored once
    new_usages = [usage for number, usage in download_usages.items() if number in DOWNLOADED]
    damage = [
        (usage["work_id"], usage["word"], usage["content_key"], 0.1, False)
        for usage in [*usages.values(), *new_usages]
    ]
    save_usage_damage_scores(
        catalog, pl.DataFrame(damage, schema=USAGE_DAMAGE_SCORES_COLUMNS, orient="row")
    )
    save_junk_exclusions(catalog, pl.DataFrame({"work_id": [work_id(3)], "word": ["attention"]}))
    save_junk_exclusions_topup(
        catalog, "topup", pl.DataFrame({"work_id": [work_id(101)], "word": ["attention"]})
    )
    for decade in (1990, 2000):
        in_decade = [number for number in NUMBERS if year_of(number) // 10 * 10 == decade]
        append_work_metadata(
            catalog, RawCell("ai", decade), [stage_metadata(number) for number in in_decade]
        )
    append_work_metadata(
        catalog,
        RawCell("ai", 1990, "attention"),
        [stage_metadata(number) for number in [2, *DOWNLOADED]],
    )
    save_coverage_counts(
        catalog,
        "2026-12-01",
        [
            coverage_count(field, decade, measure, count)
            for field in FIELDS
            for decade in (1990, 2000)
            for measure, count in (("works", 1000), ("with_abstract", 700))
        ],
    )
    return catalog


def test_the_audit_reads_the_latest_coverage_fetch(stage_catalog: CatalogConfig) -> None:
    save_coverage_counts(stage_catalog, "2026-11-30", [coverage_count("ai", 1990, "works", 5)])

    counts = load_coverage_counts(stage_catalog)

    assert counts.height == 8
    assert set(counts["fetched"]) == {"2026-12-01"}
    with pytest.raises(ValueError, match="keys"):
        save_coverage_counts(stage_catalog, "2026-12-02", [{"field": "ai"}])


def test_the_stage_writes_its_tables_page_and_metrics(stage_catalog: CatalogConfig) -> None:
    result = audit_corpus(stage_catalog, SETTINGS, CORPUS)

    folder = stage_catalog.corpus_audit.path
    for name, columns in AUDIT_TABLES.items():
        assert pl.read_parquet(folder / f"{name}.parquet").schema == columns
    periods = pl.read_parquet(folder / "periods.parquet")
    # attention's pool is its download's: records 102 to 110 and 2 (101 is excluded)
    assert periods.filter(pl.col("comparison") == CHANGE.comparison)["pool"].to_list() == [10, 0]
    # network: every fifth record, 8 in the 1990s and 4 in 2005, each counted once
    assert periods.filter(pl.col("comparison") == HELD_OUT.comparison)["pool"].to_list() == [8, 4]
    assert periods["abstract_share"].to_list() == [0.7] * 4
    downloads = pl.read_parquet(folder / "downloads.parquet")
    assert downloads.select(
        "token", "field", "decade", "download_works", "shared_works"
    ).rows() == [("attention", "ai", 1990, 11, 1)]
    metrics = json.loads(stage_catalog.corpus_audit_metrics.path.read_text(encoding="utf-8"))
    assert metrics["verdict"] == NEW_SAMPLE == result.verdict
    assert metrics["held_out_change"]["measurable"] == 0
    assert metrics["download_cells"] == 1
    assert set(metrics) == {
        "development_minimum",
        "held_out_minimum",
        "development_to_keep",
        "held_out_to_keep",
        "verdict",
        "development",
        "held_out_change",
        "held_out_stable",
        "flagged_at_home",
        "flagged_abstract_share",
        "download_cells",
        "download_cells_flagged",
    }
    page = stage_catalog.corpus_audit_page.path.read_text(encoding="utf-8")
    assert "**Track B gets a new sample.**" in page
    assert f"| {HELD_OUT.comparison} | held out change |" in page


def test_no_output_names_a_held_out_word(stage_catalog: CatalogConfig) -> None:
    audit_corpus(stage_catalog, SETTINGS, CORPUS)

    page = stage_catalog.corpus_audit_page.path.read_text(encoding="utf-8")
    metrics = stage_catalog.corpus_audit_metrics.path.read_text(encoding="utf-8")
    assert SEALED in page
    for text in (page, metrics):
        assert "network" not in text
    for name in AUDIT_TABLES:
        table = pl.read_parquet(stage_catalog.corpus_audit.path / f"{name}.parquet")
        assert "network" not in str(table.rows())


def test_the_page_shows_the_verdict_and_leaves_unknown_shares_blank() -> None:
    pool = large_pool(500, 500)
    periods, comparisons = measure([comparison()], pool.usages, pool.regular, pool.works)
    downloads = pl.DataFrame(schema=AUDIT_DOWNLOADS_COLUMNS)
    summary = summarize_audit(comparisons, downloads, thresholds=THRESHOLDS)

    page = render_audit_page(periods, comparisons, downloads, NO_COVERAGE, summary)

    assert "1 of 1 development comparisons keep at least 500 re-cut usages" in page
    assert "| attention-ai-2010 | documented change | 500 / 500 | 500 / 500 | 0.000 |" in page
    assert "No coverage counts were fetched." in page
    assert not math.isnan(comparisons["journal_divergence_bits"][0])
