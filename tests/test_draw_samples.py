"""The draw-samples stage on synthetic records: what each comparison period's samples hold.

Records 1 to 40 in the 1990s (years 1990 to 1999 by record number), 41 to 60 in 2005 and 61 to 70
in 2015, every fifth also holding the held-out word. The junk gate excludes record 3's and record
45's *attention*; the damage detector flags the usages of every fourth record. Record 13 was
sampled for psychology too. The development comparison takes *attention* in AI, the 1990s
against the 2000s; a held-out comparison of the sealed word sits beside it and is never sampled.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest
from click.testing import CliRunner

from interpretant.catalog.comparisons import COLUMNS, Comparison
from interpretant.catalog.config import CatalogConfig, read_catalog
from interpretant.catalog.junk_gate_tables import (
    save_junk_exclusions,
    save_junk_exclusions_topup,
)
from interpretant.catalog.samples import SAMPLES_COLUMNS, load_samples
from interpretant.catalog.usage_damage import USAGE_DAMAGE_SCORES_COLUMNS, save_usage_damage_scores
from interpretant.cli.draw_samples import draw_samples_command
from interpretant.pipelines.draw_samples import draw_samples
from interpretant.pipelines.params import CorpusSelection, DetectChangeSettings
from interpretant.usages.identifiers import build_draw_key
from interpretant.usages.samples import draw_sample
from tests.junk_gate_records import (
    SEALED,
    SyntheticRecord,
    work_id,
    write_download,
    write_records,
    write_words,
)

REPOSITORY = Path(__file__).resolve().parents[1]
NUMBERS = range(1, 71)
WITH_NETWORK = {number for number in NUMBERS if number % 5 == 0}
EXCLUDED = {3, 45}
SEED = 7
SETTINGS = DetectChangeSettings(sample_seed=SEED)
CORPUS = CorpusSelection(fields=("ai", "psychology"), decades=(1990, 2000, 2010))


def year_of(number: int) -> int:
    if number <= 40:
        return 1990 + number % 10
    return 2005 if number <= 60 else 2015


def build_comparison(
    n: int, *, early: str = "1990", late: str = "2000", field: str = "ai"
) -> Comparison:
    return Comparison(
        comparison=f"attention-{field}-{early.rpartition('-')[2]}",
        target="attention",
        field=field,
        early=early,
        late=late,
        n=n,
        purpose="documented_change",
        evidence="a source",
    )


HELD_OUT = Comparison(
    comparison=f"{SEALED}-ai-1990",
    target="network",
    field="ai",
    early=1990,
    late=2000,
    n=5,
    purpose="held_out_change",
    evidence="arrival",
)


def write_comparisons(catalog: CatalogConfig, comparisons: Sequence[Comparison]) -> None:
    for path, rows in (
        (catalog.comparisons.path, comparisons),
        (catalog.held_out_comparisons.path, [HELD_OUT]),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = ["\t".join(str(getattr(row, column)) for column in COLUMNS) for row in rows]
        path.write_text("\n".join(["\t".join(COLUMNS), *lines]) + "\n", encoding="utf-8")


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
    save_junk_exclusions(
        catalog,
        pl.DataFrame(
            {
                "work_id": [work_id(number) for number in [*EXCLUDED, 10]],
                "word": ["attention", "attention", "network"],
            }
        ),
    )
    damage = pl.DataFrame(
        [
            (usage["work_id"], usage["word"], usage["content_key"], 0.5, number % 4 == 0)
            for (number, _), usage in usages.items()
        ],
        schema=USAGE_DAMAGE_SCORES_COLUMNS,
        orient="row",
    )
    save_usage_damage_scores(catalog, damage)
    write_comparisons(catalog, [build_comparison(10)])
    return SimpleNamespace(
        catalog=catalog, catalog_file=tmp_path / "catalog.yaml", usages=usages, damage=damage
    )


def numbers_of(samples: pl.DataFrame) -> set[int]:
    return {int(work.removeprefix("https://openalex.org/W")) for work in samples["work_id"]}


def select(samples: pl.DataFrame, period: str, variant: str) -> pl.DataFrame:
    return samples.filter((pl.col("period") == period) & (pl.col("variant") == variant))


def test_a_sample_is_the_n_usages_with_the_smallest_draw_keys(corpus: SimpleNamespace) -> None:
    draw_samples(corpus.catalog, SETTINGS, CORPUS)

    early = select(load_samples(corpus.catalog), "early", "with_all")
    pool = [
        usage
        for (number, word), usage in corpus.usages.items()
        if word == "attention" and number <= 40
    ]
    keys = sorted(
        build_draw_key(SEED, usage["work_id"], "attention", usage["content_key"]) for usage in pool
    )
    assert early["sample_key"].to_list() == keys[:10]


def test_a_larger_n_keeps_every_usage_a_smaller_n_drew(
    corpus: SimpleNamespace,
) -> None:
    draw_samples(corpus.catalog, SETTINGS, CORPUS)
    first = load_samples(corpus.catalog)
    write_comparisons(corpus.catalog, [build_comparison(15)])

    draw_samples(corpus.catalog, SETTINGS, CORPUS)

    larger = load_samples(corpus.catalog)
    for period in ("early", "late"):
        for variant in ("main", "with_all"):
            smaller = set(select(first, period, variant)["content_key"])
            assert smaller <= set(select(larger, period, variant)["content_key"])


def test_drawing_twice_writes_the_same_table(corpus: SimpleNamespace) -> None:
    draw_samples(corpus.catalog, SETTINGS, CORPUS)
    first = load_samples(corpus.catalog)

    draw_samples(corpus.catalog, SETTINGS, CORPUS)

    assert load_samples(corpus.catalog).equals(first)


def test_a_pool_smaller_than_n_is_drawn_whole(corpus: SimpleNamespace) -> None:
    write_comparisons(corpus.catalog, [build_comparison(500)])

    result = draw_samples(corpus.catalog, SETTINGS, CORPUS)

    samples = load_samples(corpus.catalog)
    assert numbers_of(select(samples, "early", "with_all")) == set(range(1, 41))
    assert numbers_of(select(samples, "late", "with_all")) == set(range(41, 61))
    assert result.periods_short == 2


def test_main_leaves_out_excluded_and_ocr_heavy_usages_and_with_all_keeps_them(
    corpus: SimpleNamespace,
) -> None:
    write_comparisons(corpus.catalog, [build_comparison(500)])

    draw_samples(corpus.catalog, SETTINGS, CORPUS)

    samples = load_samples(corpus.catalog)
    main = select(samples, "early", "main")
    with_all = select(samples, "early", "with_all")
    flagged = {number for number in range(1, 41) if number % 4 == 0}
    assert numbers_of(main) == set(range(1, 41)) - flagged - {3}
    assert not main["is_excluded_junk"].any()
    assert not main["ocr_heavy"].any()
    assert numbers_of(with_all.filter("is_excluded_junk")) == {3}
    assert numbers_of(with_all.filter("ocr_heavy")) == flagged
    assert numbers_of(select(samples, "late", "main")) == {
        number for number in range(41, 61) if number % 4 and number != 45
    }


def test_the_samples_keep_the_spans_traits_and_part_of_each_usage(
    corpus: SimpleNamespace,
) -> None:
    draw_samples(corpus.catalog, SETTINGS, CORPUS)

    samples = load_samples(corpus.catalog)
    assert samples.schema == SAMPLES_COLUMNS
    row = samples.row(0, named=True)
    number = int(row["work_id"].removeprefix("https://openalex.org/W"))
    usage = corpus.usages[number, "attention"]
    for column in ("sentence_start", "sentence_end", "target_start", "target_end", "role"):
        assert row[column] == usage[column]
    assert row["part"] == f"ai_{row['decade']}"
    assert set(samples["part"]) == {"ai_1990", "ai_2000"}


def test_metrics_count_each_periods_pool_and_draw(corpus: SimpleNamespace) -> None:
    draw_samples(corpus.catalog, SETTINGS, CORPUS)

    metrics = json.loads(corpus.catalog.samples_metrics.path.read_text())
    assert metrics["sample_seed"] == SEED
    counts = metrics["comparisons"]["attention-ai-1990"]
    assert counts["early"]["with_all"] == {"pool": 40, "drawn": 10}
    assert counts["early"]["main"] == {"pool": 40 - 10 - 1, "drawn": 10}
    assert counts["late"]["main"] == {"pool": 20 - 5 - 1, "drawn": 10}


def test_a_comparison_period_over_two_decades_draws_from_both(corpus: SimpleNamespace) -> None:
    write_comparisons(corpus.catalog, [build_comparison(500, early="1990-2000", late="2010")])

    draw_samples(corpus.catalog, SETTINGS, CORPUS)

    samples = load_samples(corpus.catalog)
    assert numbers_of(select(samples, "early", "with_all")) == set(range(1, 61))
    assert set(select(samples, "early", "with_all")["decade"]) == {1990, 2000}
    assert numbers_of(select(samples, "late", "with_all")) == set(range(61, 71))


def test_a_comparison_in_another_field_draws_the_works_sampled_for_it(
    corpus: SimpleNamespace,
) -> None:
    write_comparisons(corpus.catalog, [build_comparison(500, field="psychology")])

    draw_samples(corpus.catalog, SETTINGS, CORPUS)

    samples = load_samples(corpus.catalog)
    assert numbers_of(select(samples, "early", "with_all")) == {13}
    assert select(samples, "late", "with_all").is_empty()


def test_no_row_or_count_of_the_held_out_word_is_written(corpus: SimpleNamespace) -> None:
    write_comparisons(corpus.catalog, [build_comparison(500)])

    result = draw_samples(corpus.catalog, SETTINGS, CORPUS)

    samples = load_samples(corpus.catalog)
    assert set(samples["word"]) == {"attention"}
    assert set(samples["comparison"]) == {"attention-ai-1990"}
    metrics = corpus.catalog.samples_metrics.path.read_text()
    assert "network" not in metrics
    assert SEALED not in metrics
    assert result.comparisons == 1


@pytest.fixture
def downloaded(corpus: SimpleNamespace) -> SimpleNamespace:
    """The corpus with a download of *attention* in the 1990s, its top-up scored."""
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
    save_junk_exclusions_topup(
        corpus.catalog,
        "topup_2026-11-29",
        pl.DataFrame({"work_id": [work_id(101)], "word": ["attention"]}),
    )
    write_comparisons(corpus.catalog, [build_comparison(500)])
    return corpus


def test_a_downloaded_word_is_sampled_from_its_download_alone(downloaded: SimpleNamespace) -> None:
    draw_samples(downloaded.catalog, SETTINGS, CORPUS)

    samples = load_samples(downloaded.catalog)
    early = select(samples, "early", "with_all")
    assert numbers_of(early) == {2, *range(101, 111)}
    assert set(early["part"]) == {"ai_1990.attention"}
    assert numbers_of(select(samples, "early", "main")) == set(range(102, 111)) - {104} | {2}
    # The 2000s hold no download, so the late period's pool is empty
    assert select(samples, "late", "with_all").is_empty()


def test_a_download_is_not_sampled_before_its_topup_writes_exclusions(
    downloaded: SimpleNamespace,
) -> None:
    shutil.rmtree(downloaded.catalog.junk_exclusions_topups.path)

    with pytest.raises(FileNotFoundError, match="top-up has written no exclusions"):
        draw_samples(downloaded.catalog, SETTINGS, CORPUS)


def test_a_usage_without_a_damage_score_stops_the_stage(corpus: SimpleNamespace) -> None:
    unscored = corpus.usages[2, "attention"]["content_key"]
    save_usage_damage_scores(
        corpus.catalog, corpus.damage.filter(pl.col("content_key") != unscored)
    )

    with pytest.raises(ValueError, match="outside the junk exclusions have no damage score"):
        draw_samples(corpus.catalog, SETTINGS, CORPUS)


def test_the_draw_takes_its_rows_in_key_order_whatever_their_order() -> None:
    usages = pl.DataFrame(
        {
            "work_id": [work_id(number) for number in range(1, 9)],
            "word": ["attention"] * 8,
            "content_key": [f"key{number}" for number in range(1, 9)],
        }
    )

    forward = draw_sample(usages, n=3, seed=SEED)
    backward = draw_sample(usages.reverse(), n=3, seed=SEED)

    assert forward.equals(backward)
    assert forward.height == 3


def test_the_command_draws_the_samples_with_the_parameters_files_seed(
    corpus: SimpleNamespace,
) -> None:
    result = CliRunner().invoke(draw_samples_command, ["--catalog", str(corpus.catalog_file)])

    assert result.exit_code == 0, result.output
    seed = DetectChangeSettings().sample_seed
    metrics = json.loads(corpus.catalog.samples_metrics.path.read_text())
    assert metrics["sample_seed"] == seed
    samples = load_samples(corpus.catalog)
    assert samples.height == 4 * 10
    assert set(samples["comparison"]) == {"attention-ai-1990"}
    record = json.loads(corpus.catalog.run_log.path.read_text().splitlines()[-1])
    assert record["command"] == "draw-samples"
    assert record["counts"] == {"comparisons": 1, "rows": 40, "periods_short": 0}
