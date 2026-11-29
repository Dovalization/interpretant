"""One row per work, and near-duplicates by MinHash, on synthetic abstracts."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from interpretant.catalog.raw import RawWork
from interpretant.corpus.deduplication import (
    NEAR_DUPLICATE,
    KeptIndex,
    build_kept_index,
    build_shingles,
    mark_download_near_duplicates,
    mark_near_duplicates,
    minhash_signatures,
)
from interpretant.corpus.removals import Removal
from interpretant.corpus.works import merge_cells
from tests.abstracts_tables import abstract_row, abstracts_table, dropped_reasons

# A long synthetic abstract, so one changed word leaves most 5-shingles shared.
WORDS = [f"term{index}" for index in range(100)]
ORIGINAL = " ".join(WORDS) + "."
REVISED = " ".join(["revised", *WORDS[1:]]) + "."
UNRELATED = " ".join(f"other{index}" for index in range(100)) + "."


def raw_work(work: int, text: str = "Models learn senses from context.") -> RawWork:
    return RawWork.model_validate(
        {
            "id": f"https://openalex.org/W{work}",
            "year": 2017,
            "type": "article",
            "authors": ["https://openalex.org/A1"],
            "abstract": text,
        }
    )


def test_merge_cells_lists_every_field_of_a_work_once() -> None:
    abstracts = merge_cells(
        [
            ("compsci", [raw_work(1), raw_work(2)]),
            ("ai", [raw_work(1, text="A later copy."), raw_work(3)]),
        ],
        source="regular",
    )
    assert [(abstract.work_id[-2:], abstract.fields) for abstract in abstracts] == [
        ("W1", ("ai", "compsci")),
        ("W2", ("compsci",)),
        ("W3", ("ai",)),
    ]
    assert abstracts[0].text == "Models learn senses from context."


def test_build_shingles_skips_removed_ranges() -> None:
    text = "One two three four five https://example.org six"
    removal = Removal(text.index("https"), text.index(" six"), "url")
    assert build_shingles(text, [removal]) == {
        b"one two three four five",
        b"two three four five six",
    }


def test_build_shingles_makes_one_shingle_of_a_short_text_and_none_of_an_empty_one() -> None:
    assert build_shingles("Two words", []) == {b"two words"}
    assert build_shingles("", []) == set()


def signatures_of(table: pl.DataFrame) -> dict[str, np.ndarray]:
    """Every row's signature by work id, as the build makes them in its workers."""
    signatures, has_shingles = minhash_signatures(
        table["text"].to_list(), table["removals"].to_list()
    )
    rows = zip(table["work_id"], signatures, has_shingles, strict=True)
    return {work_id: signature for work_id, signature, has_any in rows if has_any}


def test_minhash_signatures_match_for_the_same_text_and_skip_an_empty_one() -> None:
    signatures, has_shingles = minhash_signatures([ORIGINAL, "", ORIGINAL], [[], [], []])
    assert has_shingles.tolist() == [True, False, True]
    assert (signatures[0] == signatures[2]).all()


def test_mark_near_duplicates_keeps_the_earliest_and_records_it() -> None:
    table = abstracts_table(
        [
            abstract_row(1, [REVISED], year=2019),
            abstract_row(2, [ORIGINAL], year=2015),
            abstract_row(3, [UNRELATED], year=2016),
        ]
    )
    marked = mark_near_duplicates(
        table, threshold=0.8, candidate_threshold=0.6, signatures=signatures_of(table)
    )
    assert dropped_reasons(marked) == {1: NEAR_DUPLICATE, 2: None, 3: None}
    assert marked["duplicate_of"].to_list() == [table["work_id"][1], None, None]


def exact_jaccard(first: str, second: str) -> float:
    left, right = build_shingles(first, []), build_shingles(second, [])
    return len(left & right) / len(left | right)


@pytest.mark.parametrize(("extra_words", "expected"), [(10, NEAR_DUPLICATE), (30, None)])
def test_mark_near_duplicates_decides_on_the_exact_similarity(
    extra_words: int, expected: str | None
) -> None:
    longer = ORIGINAL.removesuffix(".") + " " + " ".join(f"extra{n}" for n in range(extra_words))
    assert (exact_jaccard(ORIGINAL, longer) >= 0.8) == (expected is not None)
    table = abstracts_table([abstract_row(1, [ORIGINAL], year=2015), abstract_row(2, [longer])])
    marked = mark_near_duplicates(
        table, threshold=0.8, candidate_threshold=0.5, signatures=signatures_of(table)
    )
    assert dropped_reasons(marked)[2] == expected


def test_mark_near_duplicates_refuses_a_candidate_threshold_above_the_threshold() -> None:
    table = abstracts_table([abstract_row(1, [ORIGINAL])])
    with pytest.raises(ValueError, match="candidate threshold"):
        mark_near_duplicates(table, threshold=0.6, candidate_threshold=0.8, signatures={})


def test_mark_near_duplicates_ignores_abstracts_already_dropped() -> None:
    table = abstracts_table(
        [
            abstract_row(1, [ORIGINAL], year=2015, dropped_reason="web_scrape"),
            abstract_row(2, [REVISED], year=2019),
        ]
    )
    marked = mark_near_duplicates(
        table, threshold=0.8, candidate_threshold=0.6, signatures=signatures_of(table)
    )
    assert dropped_reasons(marked) == {1: "web_scrape", 2: None}


def test_mark_near_duplicates_compares_the_kept_text_only() -> None:
    footer = "Copyright notice repeated on every page of this publisher's site today."
    first = abstract_row(1, [ORIGINAL, footer], year=2015)
    second = abstract_row(2, [UNRELATED, footer], year=2016)
    for row in (first, second):
        footer_range = row["sentences"][1]
        row["removals"] = [
            {"start": footer_range["start"], "end": footer_range["end"], "reason": "footer"}
        ]
    table = abstracts_table([first, second])
    marked = mark_near_duplicates(
        table, threshold=0.5, candidate_threshold=0.4, signatures=signatures_of(table)
    )
    assert dropped_reasons(marked) == {1: None, 2: None}


THIRD = " ".join(f"third{index}" for index in range(100)) + "."
THIRD_REVISED = " ".join(["revised", *THIRD.split()[1:]])


def regular_index() -> KeptIndex:
    """The kept regular works: 1 holds the original text, 2 an unrelated one."""
    regular = abstracts_table(
        [abstract_row(1, [ORIGINAL], year=2015), abstract_row(2, [UNRELATED], year=2016)]
    )
    return build_kept_index(regular, signatures_of(regular), candidate_threshold=0.6)


def download_table() -> pl.DataFrame:
    """Work 1 again, an earlier revision of its text, and a new text with its later revision."""
    return abstracts_table(
        [
            abstract_row(1, [ORIGINAL], year=2015),
            abstract_row(3, [REVISED], year=2010),
            abstract_row(4, [THIRD], year=2012),
            abstract_row(5, [THIRD_REVISED], year=2014),
        ]
    )


def test_a_download_is_checked_against_the_kept_regular_works_and_its_own() -> None:
    download = download_table()

    marked = mark_download_near_duplicates(
        download, regular_index(), threshold=0.8, signatures=signatures_of(download)
    )

    # Its own regular copy does not drop work 1; work 3 is dropped though it is the earlier one
    assert dropped_reasons(marked) == {1: None, 3: NEAR_DUPLICATE, 4: None, 5: NEAR_DUPLICATE}
    work_ids = download["work_id"]
    assert marked["duplicate_of"].to_list() == [None, work_ids[0], None, work_ids[2]]


def test_the_index_serves_the_next_download_as_it_was() -> None:
    kept = regular_index()
    download = download_table()
    later = abstracts_table([abstract_row(6, [THIRD_REVISED], year=2020)])

    first = mark_download_near_duplicates(
        download, kept, threshold=0.8, signatures=signatures_of(download)
    )
    again = mark_download_near_duplicates(
        download, kept, threshold=0.8, signatures=signatures_of(download)
    )
    other = mark_download_near_duplicates(
        later, kept, threshold=0.8, signatures=signatures_of(later)
    )

    assert again.equals(first)
    # Another download is not compared with the first one's works
    assert dropped_reasons(other) == {6: None}


def test_a_download_ignores_its_abstracts_already_dropped() -> None:
    download = abstracts_table(
        [
            abstract_row(4, [THIRD], year=2012, dropped_reason="too_short"),
            abstract_row(5, [THIRD_REVISED], year=2014),
        ]
    )

    marked = mark_download_near_duplicates(
        download, regular_index(), threshold=0.8, signatures=signatures_of(download)
    )

    assert dropped_reasons(marked) == {4: "too_short", 5: None}
