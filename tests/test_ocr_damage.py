"""The junk gate's OCR damage score: the words read, which are known, and its check."""

from __future__ import annotations

import numpy as np
import pytest

from interpretant.review.ocr_damage import (
    build_corpus_words,
    compute_auc_inside_groups,
    compute_damage_check,
    compute_ocr_check,
    count_document_frequencies,
    count_unknown_words,
    find_lower_case_words,
    find_mostly_damaged_cut,
)


def test_lower_case_words_skip_capitals_short_words_digits_and_left_out_spans() -> None:
    text = "The model ran 3 tbe-qnick tests in UNESCO data, removed here."
    removed = (text.index("removed"), len(text))

    words = find_lower_case_words(text, min_letters=3, left_out=[removed])

    assert words == ["model", "ran", "tbe", "qnick", "tests", "data"]


def test_a_sentences_words_leave_out_the_target_and_the_text_around() -> None:
    text = "Before. The network learns every network weight. After."
    sentence = (text.index("The"), text.index(" After"))
    target = (text.index("network"), text.index("network") + len("network"))

    words = find_lower_case_words(text, min_letters=3, within=sentence, left_out=[target])

    assert words == ["learns", "every", "network", "weight"]


def test_document_frequencies_count_each_text_once_per_word() -> None:
    frequencies = count_document_frequencies(
        ["the cat sat on the cat", "a cat ran", "Cat"], min_letters=3
    )

    assert frequencies.rows() == [("cat", 2), ("ran", 1), ("sat", 1), ("the", 1)]


def test_corpus_words_are_those_in_enough_works_over_every_part() -> None:
    first = count_document_frequencies(["glial cells", "glial"], min_letters=3)
    second = count_document_frequencies(["glial", "cells"], min_letters=3)

    assert build_corpus_words([first, second], min_works=3) == {"glial"}
    assert build_corpus_words([first, second], min_works=2) == {"glial", "cells"}
    assert build_corpus_words([], min_works=1) == frozenset()


def test_a_word_is_unknown_when_neither_the_corpus_nor_the_dictionary_knows_it() -> None:
    words = ["model", "tbe", "connectome", "qnick", "children"]

    assert count_unknown_words(words, frozenset()) == 3
    assert count_unknown_words(words, frozenset({"connectome"})) == 2


def test_the_ocr_check_reads_the_auc_and_the_cut_that_separates_best() -> None:
    scores = np.array([0.0, 0.1, 0.2, 0.3, 0.5, 0.6, 0.8, 0.9])
    damaged = np.array([False, False, False, True, True, False, True, True])

    check = compute_ocr_check(scores, damaged)

    assert check.auc == pytest.approx(14 / 16)
    assert check.best_cut == pytest.approx(0.3)
    assert (check.sensitivity, check.specificity) == (1.0, 0.75)
    assert check.meets_bar
    assert (check.sentences, check.damaged) == (8, 4)


def test_the_ocr_check_needs_both_damaged_and_undamaged_sentences() -> None:
    with pytest.raises(ValueError, match="both"):
        compute_ocr_check(np.array([0.1, 0.2]), np.array([False, False]))


def test_the_mostly_damaged_cut_is_the_lowest_score_with_half_damaged_at_or_above() -> None:
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
    damaged = np.array([True, False, True, True, False, False, False, False])

    # At 0.4 and above: 3 damaged of 6; at 0.3 and above: 3 of 7
    assert find_mostly_damaged_cut(scores, damaged, share=0.5) == pytest.approx(0.4)
    assert find_mostly_damaged_cut(scores, damaged, share=0.75) == pytest.approx(0.6)
    assert find_mostly_damaged_cut(scores, damaged, share=1.0) == pytest.approx(0.9)


def test_the_cut_reads_equal_scores_together() -> None:
    scores = np.array([0.9, 0.5, 0.5, 0.5, 0.1])
    damaged = np.array([True, True, False, False, False])

    # The three sentences at 0.5 stand or fall together: with them, 2 damaged of 4
    assert find_mostly_damaged_cut(scores, damaged, share=0.5) == pytest.approx(0.5)
    assert find_mostly_damaged_cut(scores, damaged, share=0.6) == pytest.approx(0.9)


def test_there_is_no_cut_when_no_score_has_the_share_at_or_above_it() -> None:
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    damaged = np.array([False, False, False, True])

    assert find_mostly_damaged_cut(scores, damaged, share=0.5) is None


def test_the_auc_inside_groups_is_weighted_by_the_damaged_counts() -> None:
    scores = np.array([0.9, 0.1, 0.2, 0.8, 0.7, 0.6, 0.5, 0.4])
    damaged = np.array([True, False, True, False, True, True, False, False])
    groups = np.array([1950, 1950, 1960, 1960, 1970, 1970, 1970, 1980])

    # 1950: 1.0 with 1 damaged; 1960: 0.0 with 1; 1970: 1.0 with 2; 1980 has no damaged sentence
    assert compute_auc_inside_groups(scores, damaged, groups) == pytest.approx(3 / 4)


def test_the_auc_inside_groups_needs_a_group_with_both_kinds() -> None:
    with pytest.raises(ValueError, match="no group"):
        compute_auc_inside_groups(
            np.array([0.9, 0.1]), np.array([True, False]), np.array([1950, 1960])
        )


def test_the_damage_check_reads_the_areas_the_cut_and_what_it_flags() -> None:
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
    damaged = np.array([True, False, True, True, False, False, True, False])
    groups = np.array([1950, 1950, 1950, 1950, 1960, 1960, 1960, 1960])

    check = compute_damage_check(scores, damaged, groups, share=0.6)

    assert (check.sentences, check.damaged) == (8, 4)
    assert check.auc == pytest.approx(11 / 16)
    # 1950: 1 of 3 pairs in order, 3 damaged; 1960: 1 of 3 pairs, 1 damaged
    assert check.auc_inside_groups == pytest.approx(1 / 3)
    # At 0.5 and above: 3 damaged of 5
    assert check.cut == pytest.approx(0.5)
    assert check.flagged_share == pytest.approx(5 / 8)
    assert check.found_share == pytest.approx(0.75)
    assert check.damaged_share_of_flagged == pytest.approx(0.6)


def test_the_damage_check_without_a_cut_flags_nothing() -> None:
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    damaged = np.array([False, False, False, True])

    check = compute_damage_check(scores, damaged, np.array([1950] * 4), share=0.5)

    assert check.cut is None
    assert (check.flagged_share, check.found_share) == (0.0, 0.0)
    assert check.damaged_share_of_flagged is None


def test_the_damage_check_needs_both_damaged_and_undamaged_sentences() -> None:
    with pytest.raises(ValueError, match="both"):
        compute_damage_check(
            np.array([0.1, 0.2]), np.array([True, True]), np.array([1950, 1950]), share=0.5
        )
