"""The download trial's yield (`scripts/evidence/download_trial.py`): forms, counts and sizes."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from interpretant.catalog.raw import RawCell
from interpretant.catalog.words import Word

REPOSITORY = Path(__file__).resolve().parents[1]
ATTENTION = Word(lemma="attention", pos=("NOUN",), match="lemma", held_out=False)
HAVING = Word(lemma="having", pos=("VERB",), match="form", held_out=False)


def load_script() -> ModuleType:
    """The trial script as a module."""
    path = REPOSITORY / "scripts" / "evidence" / "download_trial.py"
    spec = importlib.util.spec_from_file_location("download_trial_script", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["download_trial_script"] = module
    spec.loader.exec_module(module)
    return module


script = load_script()


def test_a_lemma_match_takes_the_plural_and_a_form_match_only_the_form() -> None:
    attention = script.build_form_pattern(ATTENTION)
    having = script.build_form_pattern(HAVING)

    assert attention.search("Attention is studied.")
    assert attention.search("two attentions")
    assert not attention.search("attentional control")
    assert having.search("After having read it")
    assert not having.search("They have it; she has it; havings")


def test_a_cell_counts_the_form_the_pooled_works_and_the_overlap() -> None:
    trial = {
        "W1": "We study attention.",
        "W2": "Attentional control only.",
        "W3": "Attention again.",
        "W4": "No match here.",
    }
    regular = {
        "W3": "Attention again, edited.",
        "W4": "No match here.",
        "W5": "attention in a junk record",
        "W6": "Selective attention.",
        "W7": "Nothing.",
    }

    cell = script.measure_cell(
        RawCell("ai", 2010, "attention"), ATTENTION, trial, regular, {"W3", "W6"}, total=4200
    )

    assert (cell.received, cell.with_form, cell.total) == (4, 2, 4200)
    assert (cell.regular_with_form, cell.regular_pooled) == (3, 2)
    assert (cell.in_regular, cell.differing) == (2, 1)
    assert cell.form_share == 0.5
    assert cell.usage_yield == 0.5 * (2 / 3)


def test_the_works_needed_carry_the_margin_and_stop_at_the_total() -> None:
    assert script.count_works_needed(500, 0.25, 100_000) == 2500
    assert script.count_works_needed(500, 0.25, 1800) == 1800
    assert script.count_works_needed(500, 0.0, 1800) == 1800


def test_the_table_has_a_row_per_cell() -> None:
    cell = script.measure_cell(
        RawCell("ai", 2010, "attention"), ATTENTION, {"W1": "attention"}, {}, set(), total=10
    )

    table = script.render([cell], 500)

    assert table.splitlines()[1].startswith("attention | ai | 2010 | 10 | 1 | 100.0% | 0.0% (0/0)")
