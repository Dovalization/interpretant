"""XL-LEXEME's input preparation on synthetic inputs (``embeddings.encoders``).

The encoder's weights are not loaded here.
"""

from __future__ import annotations

from dataclasses import dataclass

from interpretant.embeddings.encoders import (
    MAX_SEQUENCE,
    XL_LEXEME,
    XL_LEXEME_REVISION,
    XL_LEXEME_SPEC,
    Usage,
    centred,
    length_batches,
    marked_tokens,
    usage_input_ids,
)


def split(text: str) -> list[str]:
    return text.split()


def test_the_word_is_wrapped_in_markers_and_its_span_runs_from_one_marker_to_the_other() -> None:
    usage = Usage("the quick fox jumps", 10, 13)

    tokens, first, last = marked_tokens(usage, split)

    assert tokens == ["the", "quick", "<t>", "fox", "</t>", "jumps"]
    assert tokens[first:last] == ["<t>", "fox", "</t>"]


def test_a_word_at_the_start_or_the_end_has_no_empty_context_tokenised() -> None:
    calls: list[str] = []

    def recording(text: str) -> list[str]:
        calls.append(text)
        return text.split()

    marked_tokens(Usage("fox", 0, 3), recording)

    assert calls == ["<t>", "fox", "</t>"]


def test_centring_keeps_the_target_and_takes_equal_room_on_both_sides() -> None:
    tokens = [f"l{n}" for n in range(10)] + ["<t>", "w", "</t>"] + [f"r{n}" for n in range(10)]

    kept = centred(tokens, 10, 13, 9)

    assert kept == ["l7", "l8", "l9", "<t>", "w", "</t>", "r0", "r1", "r2"]


def test_centring_cuts_only_the_long_side_and_leaves_the_short_sides_room_unused() -> None:
    tokens = ["l0", "<t>", "w", "</t>"] + [f"r{n}" for n in range(10)]

    kept = centred(tokens, 1, 4, 9)

    assert kept == ["l0", "<t>", "w", "</t>", "r0", "r1", "r2"]


def test_length_batches_cover_every_index_once_shortest_first() -> None:
    lengths = [5, 50, 12, 128, 7, 30, 128, 9]
    batches = length_batches(lengths, batch_size=3)
    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))
    flat = [lengths[i] for b in batches for i in b]
    assert flat == sorted(flat)
    assert all(len(b) <= 3 for b in batches)


def test_token_budget_puts_more_short_sequences_in_a_batch() -> None:
    lengths = [10] * 40 + [100] * 4
    batches = length_batches(lengths, batch_size=8, max_tokens=200)
    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))
    assert all(max(lengths[i] for i in b) * len(b) <= 200 for b in batches)
    assert len(batches[0]) == 20
    assert len(batches[-1]) == 2


@dataclass(frozen=True)
class WordTokenizer:
    """A tokenizer that splits on spaces; a token's id is its length."""

    cls_token: str = "<s>"
    sep_token: str = "</s>"

    def tokenize(self, text: str) -> list[str]:
        return text.split()

    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return [len(token) for token in tokens]


def test_the_input_ids_mark_the_target_between_the_special_tokens() -> None:
    ids = usage_input_ids(WordTokenizer(), Usage("a quick fox", 8, 11))

    # <s> a quick <t> fox </t> </s>, each token's id its length
    assert ids == [3, 1, 5, 3, 3, 4, 4]


def test_a_long_context_is_centred_on_the_target_within_the_window() -> None:
    words = [f"w{number:03d}" for number in range(300)]
    text = " ".join(words)
    start = text.index("w150")

    ids = usage_input_ids(WordTokenizer(), Usage(text, start, start + 4))

    # 61 words of room on each side of <t> w150 </t>, between <s> and </s>
    assert len(ids) == 1 + 61 + 3 + 61 + 1 <= MAX_SEQUENCE
    assert (ids[0], ids[62], ids[64], ids[-1]) == (3, 3, 4, 4)


def test_the_xl_lexeme_spec_pins_the_published_weights_and_their_window() -> None:
    assert (XL_LEXEME_SPEC.model, XL_LEXEME_SPEC.revision) == (XL_LEXEME, XL_LEXEME_REVISION)
    assert XL_LEXEME_SPEC.max_tokens == MAX_SEQUENCE == 128
    assert XL_LEXEME_SPEC.stored_float_type == "float16"
