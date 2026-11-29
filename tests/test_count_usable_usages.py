"""The count-usable-usages stage on synthetic records: what counts as a usable usage.

Records 1 to 40 in the 1990s (years 1990 to 1999 by record number) and 41 to 60 in 2005, every
fifth also holding the held-out word. Record 7 is dropped and record 8 is not from a regular
sample; the junk gate excludes record 3's *attention* and record 10's held-out usage; the damage
detector flags the usages of every fourth record.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest

from interpretant.catalog.abstracts import load_abstracts_part, save_abstracts
from interpretant.catalog.config import read_catalog
from interpretant.catalog.gap_report_tables import USABLE_USAGES_COLUMNS, load_usable_usages
from interpretant.catalog.junk_gate_tables import save_junk_exclusions
from interpretant.catalog.usage_damage import USAGE_DAMAGE_SCORES_COLUMNS, save_usage_damage_scores
from interpretant.pipelines.count_usable_usages import count_usable_usages
from interpretant.usages.usable_usages import sum_by_decade
from tests.junk_gate_records import SyntheticRecord, work_id, write_records, write_words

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
        SyntheticRecord(number, year_of(number), is_junk=False, has_network=number in WITH_NETWORK)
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


def expected(numbers: range, word: str) -> int:
    held = word == "network"
    excluded = {10} if held else {3}
    return sum(
        1
        for number in numbers
        if (not held or number in WITH_NETWORK)
        and number not in NOT_COUNTED
        and number not in excluded
    )


def test_usable_usages_leave_out_dropped_downloaded_and_excluded_usages(
    corpus: SimpleNamespace,
) -> None:
    result = count_usable_usages(corpus.catalog)

    usable = load_usable_usages(corpus.catalog)
    assert usable.schema == USABLE_USAGES_COLUMNS
    by_decade = {
        (word, decade): count for word, _, decade, count, _ in sum_by_decade(usable).iter_rows()
    }
    assert by_decade == {
        ("attention", 1990): expected(range(1, 41), "attention"),
        ("attention", 2000): expected(range(41, 61), "attention"),
        ("network", 1990): expected(range(1, 41), "network"),
        ("network", 2000): expected(range(41, 61), "network"),
    }
    assert result.usable == sum(by_decade.values())
    assert set(usable["field"]) == {"ai"}


def test_the_count_is_per_year_and_counts_the_ocr_heavy_usages(corpus: SimpleNamespace) -> None:
    count_usable_usages(corpus.catalog)

    usable = load_usable_usages(corpus.catalog)
    attention_1994 = usable.filter((pl.col("word") == "attention") & (pl.col("year") == 1994))
    # Records 4, 14, 24 and 34: all counted, and 4, 24 flagged (every fourth record)
    assert attention_1994.select("usable", "ocr_heavy").row(0) == (4, 2)
    assert sorted(set(usable.filter(pl.col("decade") == 1990)["year"])) == list(range(1990, 2000))


def test_a_usable_usage_without_a_damage_score_stops_the_stage(corpus: SimpleNamespace) -> None:
    save_usage_damage_scores(corpus.catalog, corpus.damage.slice(1))

    with pytest.raises(ValueError, match="1 usable usages of ai have no damage score"):
        count_usable_usages(corpus.catalog)
