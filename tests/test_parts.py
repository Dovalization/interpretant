"""The parts of the corpus tables (`catalog/parts.py`): names, sources and download tokens."""

from __future__ import annotations

from pathlib import Path

import pytest

from interpretant.catalog.parts import Part, parse_part, part_path
from interpretant.catalog.words import Word

SEALED = "held-out:0123456789ab"


@pytest.mark.parametrize(
    ("name", "part"),
    [
        ("ai_2010", Part("ai", 2010)),
        ("histphilsci_1950", Part("histphilsci", 1950)),
        ("ai_2010.attention", Part("ai", 2010, "attention")),
        (
            "communication_2000.information-processing",
            Part("communication", 2000, "information-processing"),
        ),
        ("ai_1990.h-0123456789ab", Part("ai", 1990, "h-0123456789ab")),
    ],
)
def test_a_part_name_parses_and_is_rebuilt(name: str, part: Part) -> None:
    assert parse_part(name) == part
    assert part.name == name


def test_a_part_knows_its_source() -> None:
    assert Part("ai", 2010).source == "regular"
    assert not Part("ai", 2010).is_download
    assert Part("ai", 2010, "attention").source == "download:attention"
    assert Part("ai", 2010, "attention").is_download


def test_regular_parts_sort_before_downloads() -> None:
    parts = [Part("ai", 2010, "attention"), Part("ai", 2010), Part("ai", 2000)]

    assert sorted(parts) == [Part("ai", 2000), Part("ai", 2010), Part("ai", 2010, "attention")]


@pytest.mark.parametrize(
    "name", ["ai", "ai_201", "AI_2010", "ai_2010.", "ai_2010.Attention", "ai-2010", "ai_2010.a b"]
)
def test_a_malformed_part_name_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="is not"):
        parse_part(name)


def test_a_download_token_is_the_lemma_or_a_held_out_words_sealed_hex() -> None:
    development = Word(lemma="information processing", pos=("NOUN",), match="lemma", held_out=False)
    held_out = Word(lemma="secret", pos=("NOUN",), match="lemma", held_out=True, sealed_name=SEALED)

    assert development.download_token == "information-processing"
    assert held_out.download_token == "h-0123456789ab"
    assert "secret" not in held_out.download_token
    assert parse_part(Part("ai", 2010, held_out.download_token).name).token == "h-0123456789ab"


def test_a_download_part_has_a_safe_file_name(tmp_path: Path) -> None:
    assert part_path(tmp_path, "ai_2010.attention", ".parquet").name == "ai_2010.attention.parquet"
