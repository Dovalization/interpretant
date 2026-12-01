"""The count-usage-pools stage on synthetic records: what a word's pool holds.

Records 1 to 40 in the 1990s (years 1990 to 1999 by record number) and 41 to 60 in 2005, every
fifth also holding the held-out word. Record 7 is dropped and record 8 is not from a regular
sample; the junk gate excludes record 3's *attention* and record 10's held-out usage; the damage
detector flags the usages of every fourth record. Record 13 was sampled for psychology too.

With a download of *attention*, that word's pool comes from the download alone: records 101 to 110
(1995) and a copy of regular record 2. The top-up's exclusions leave out record 101, and the
damage detector flags record 104.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from interpretant.catalog.abstracts import load_abstracts_part, save_abstracts
from interpretant.catalog.config import read_catalog
from interpretant.catalog.gap_report_tables import USAGE_POOLS_COLUMNS, load_usage_pools
from interpretant.catalog.junk_gate_tables import (
    load_junk_exclusions,
    save_junk_exclusions,
    save_junk_exclusions_topup,
)
from interpretant.catalog.usage_damage import (
    USAGE_DAMAGE_SCORES_COLUMNS,
    USAGE_KEY,
    save_usage_damage_scores,
)
from interpretant.catalog.usages import load_usages_part
from interpretant.pipelines.count_usage_pools import count_usage_pools
from interpretant.usages.usage_pools import (
    POOL_USAGE_COLUMNS,
    find_part_pool_usages,
    read_sources,
    sum_by_decade,
)
from tests.junk_gate_records import (
    SyntheticRecord,
    work_id,
    write_download,
    write_records,
    write_words,
)

REPOSITORY = Path(__file__).resolve().parents[1]
NUMBERS = range(1, 61)
WITH_NETWORK = {number for number in NUMBERS if number % 5 == 0}
NOT_COUNTED = {7, 8}


def year_of(number: int) -> int:
    return 1990 + number % 10 if number <= 40 else 2005


@pytest.fixture
def corpus(tmp_path: Path) -> SimpleNamespace:
    shutil.copy(REPOSITORY / "catalog.yaml", tmp_path / "catalog.yaml")
    catalog = read_catalog(tmp_path / "catalog.yaml")
    write_words(catalog)
    records = [
        SyntheticRecord(
            number,
            year_of(number),
            is_junk=False,
            has_network=number in WITH_NETWORK,
            fields=("ai", "psychology") if number == 13 else ("ai",),
        )
        for number in NUMBERS
    ]
    usages = write_records(catalog, records)
    abstracts = load_abstracts_part(catalog, "ai_1990").with_columns(
        pl.when(pl.col("work_id") == work_id(7))
        .then(pl.lit("too_short"))
        .otherwise(pl.col("dropped_reason"))
        .alias("dropped_reason"),
        pl.when(pl.col("work_id") == work_id(8))
        .then(pl.lit("download:attention"))
        .otherwise(pl.col("source"))
        .alias("source"),
    )
    save_abstracts(catalog, abstracts, "ai_1990")
    save_junk_exclusions(
        catalog,
        pl.DataFrame({"work_id": [work_id(3), work_id(10)], "word": ["attention", "network"]}),
    )
    damage = pl.DataFrame(
        [
            (
                usage["work_id"],
                usage["word"],
                usage["content_key"],
                0.9 if number % 4 == 0 else 0.1,
                number % 4 == 0,
            )
            for (number, _), usage in usages.items()
        ],
        schema=USAGE_DAMAGE_SCORES_COLUMNS,
        orient="row",
    )
    save_usage_damage_scores(catalog, damage)
    return SimpleNamespace(catalog=catalog, damage=damage)


def expected(numbers: range, word: str) -> tuple[int, int]:
    """The pool and the OCR-heavy usages beside it: every fourth record is flagged."""
    held = word == "network"
    excluded = {10} if held else {3}
    counted = [
        number
        for number in numbers
        if (not held or number in WITH_NETWORK)
        and number not in NOT_COUNTED
        and number not in excluded
    ]
    flagged = sum(1 for number in counted if number % 4 == 0)
    return len(counted) - flagged, flagged


def test_pools_leave_out_dropped_downloaded_excluded_and_ocr_heavy_usages(
    corpus: SimpleNamespace,
) -> None:
    result = count_usage_pools(corpus.catalog)

    pools = load_usage_pools(corpus.catalog)
    assert pools.schema == USAGE_POOLS_COLUMNS
    by_decade = {
        (word, decade): (pool, ocr_heavy)
        for word, field, decade, pool, ocr_heavy in sum_by_decade(pools).iter_rows()
        if field == "ai"
    }
    assert by_decade == {
        ("attention", 1990): expected(range(1, 41), "attention"),
        ("attention", 2000): expected(range(41, 61), "attention"),
        ("network", 1990): expected(range(1, 41), "network"),
        ("network", 2000): expected(range(41, 61), "network"),
    }
    assert result.pool == sum(pool for pool, _ in by_decade.values())
    assert result.ocr_heavy == sum(flagged for _, flagged in by_decade.values())
    assert set(pools["field"]) == {"ai", "psychology", "all"}
    assert set(pools["source"]) == {"regular"}


def test_a_work_counts_in_each_of_its_fields_and_once_over_all_fields(
    corpus: SimpleNamespace,
) -> None:
    count_usage_pools(corpus.catalog)

    pools = load_usage_pools(corpus.catalog)
    # Every record lists AI, so the rows over all fields equal AI's
    once = pools.filter(pl.col("field") == "all").drop("field")
    assert once.equals(pools.filter(pl.col("field") == "ai").drop("field"))
    # Record 13 (1993) is the only one sampled for psychology too
    psychology = pools.filter(pl.col("field") == "psychology")
    assert psychology.select("word", "year", "pool", "ocr_heavy").rows() == [
        ("attention", 1993, 1, 0)
    ]


def test_the_count_is_per_year_with_the_ocr_heavy_usages_beside_the_pool(
    corpus: SimpleNamespace,
) -> None:
    count_usage_pools(corpus.catalog)

    pools = load_usage_pools(corpus.catalog)
    attention_1994 = pools.filter((pl.col("word") == "attention") & (pl.col("year") == 1994))
    # Records 4, 14, 24 and 34: 4 and 24 are flagged (every fourth record), 14 and 34 pooled
    assert attention_1994.select("pool", "ocr_heavy").row(0) == (2, 2)
    assert sorted(set(pools.filter(pl.col("decade") == 1990)["year"])) == list(range(1990, 2000))


def test_the_pool_usages_are_one_row_per_non_junk_usage_with_its_ocr_flag(
    corpus: SimpleNamespace,
) -> None:
    usages = find_part_pool_usages(
        load_usages_part(corpus.catalog, "ai_1990", [*USAGE_KEY, "drawn"]),
        load_abstracts_part(
            corpus.catalog,
            "ai_1990",
            ["work_id", "year", "decade", "fields", "source", "dropped_reason"],
        ),
        load_junk_exclusions(corpus.catalog),
        corpus.damage,
        part="ai_1990",
        download_sources={},
    )

    assert usages.columns == POOL_USAGE_COLUMNS
    attention = usages.filter(pl.col("word") == "attention")
    # Records 1 to 40 less 7 (dropped), 8 (not regular) and 3 (excluded); OCR-heavy ones stay
    assert attention.height == 37
    assert attention["ocr_heavy"].sum() == expected(range(1, 41), "attention")[1]
    assert attention.filter(pl.col("work_id") == work_id(13))["fields"].to_list() == [
        ["ai", "psychology"]
    ]


def test_a_non_junk_usage_without_a_damage_score_stops_the_stage(corpus: SimpleNamespace) -> None:
    save_usage_damage_scores(corpus.catalog, corpus.damage.slice(1))

    with pytest.raises(
        ValueError, match=r"1 usages of ai_\d+ outside the junk exclusions have no damage score"
    ):
        count_usage_pools(corpus.catalog)


@pytest.fixture
def downloaded(corpus: SimpleNamespace) -> SimpleNamespace:
    """The corpus with a download of *attention* in the 1990s, scored for damage."""
    records = [
        SyntheticRecord(number, 1995, is_junk=False, has_network=False)
        for number in [2, *range(101, 111)]
    ]
    usages = write_download(corpus.catalog, records, part="ai_1990.attention", scored=())
    added = pl.DataFrame(
        [
            (usage["work_id"], "attention", usage["content_key"], 0.5, number == 104)
            for number, usage in usages.items()
            if number > 100
        ],
        schema=USAGE_DAMAGE_SCORES_COLUMNS,
        orient="row",
    )
    save_usage_damage_scores(corpus.catalog, pl.concat([corpus.damage, added]))
    return corpus


def write_topup_exclusions(corpus: SimpleNamespace) -> None:
    save_junk_exclusions_topup(
        corpus.catalog,
        "topup_2026-11-29",
        pl.DataFrame({"work_id": [work_id(101)], "word": ["attention"]}),
    )


def test_a_downloaded_words_pool_comes_from_its_download_alone(
    downloaded: SimpleNamespace,
) -> None:
    write_topup_exclusions(downloaded)

    count_usage_pools(downloaded.catalog)

    pools = load_usage_pools(downloaded.catalog)
    attention = pools.filter((pl.col("word") == "attention") & (pl.col("field") == "ai"))
    # Records 2 and 102 to 110, less 104 (OCR-heavy); 101 is excluded by the top-up. Record 8
    # (1998, OCR-heavy) is the corpus's one abstract already marked as *attention*'s download
    assert attention.select("source", "decade", "year", "pool", "ocr_heavy").rows() == [
        ("download:attention", 1990, 1995, 9, 1),
        ("download:attention", 1990, 1998, 0, 1),
    ]
    assert read_sources(pools) == {"attention": "download:attention", "network": "regular"}


def test_a_download_changes_no_other_words_pool(downloaded: SimpleNamespace) -> None:
    write_topup_exclusions(downloaded)

    count_usage_pools(downloaded.catalog)

    network = load_usage_pools(downloaded.catalog).filter(pl.col("word") == "network")
    by_decade = {
        decade: (pool, ocr_heavy)
        for _, field, decade, pool, ocr_heavy in sum_by_decade(network).iter_rows()
        if field == "ai"
    }
    assert by_decade == {
        1990: expected(range(1, 41), "network"),
        2000: expected(range(41, 61), "network"),
    }


def test_downloads_are_not_counted_before_a_topup_writes_its_exclusions(
    downloaded: SimpleNamespace,
) -> None:
    with pytest.raises(FileNotFoundError, match="top-up has written no exclusions"):
        count_usage_pools(downloaded.catalog)


def test_the_exclusions_hold_the_gates_and_every_topups(downloaded: SimpleNamespace) -> None:
    write_topup_exclusions(downloaded)

    exclusions = load_junk_exclusions(downloaded.catalog)

    assert exclusions.rows() == [
        (work_id(10), "network"),
        (work_id(101), "attention"),
        (work_id(3), "attention"),
    ]


def test_a_download_part_of_no_word_is_refused(downloaded: SimpleNamespace) -> None:
    write_topup_exclusions(downloaded)
    folder = downloaded.catalog.abstracts.path
    shutil.copy(folder / "ai_1990.attention.parquet", folder / "ai_1990.memory.parquet")

    with pytest.raises(
        ValueError, match=r"download parts of no word in the word table: \['memory'\]"
    ):
        count_usage_pools(downloaded.catalog)


def test_a_word_with_two_sources_in_the_pools_is_refused() -> None:
    pools = pl.DataFrame(
        {"word": ["attention", "attention"], "source": ["regular", "download:attention"]}
    )

    with pytest.raises(ValueError, match="two sources"):
        read_sources(pools)
