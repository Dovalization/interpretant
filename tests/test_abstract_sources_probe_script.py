"""The probe of other abstract sources (`scripts/evidence/abstract_sources_probe.py`): counts."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

REPOSITORY = Path(__file__).resolve().parents[1]


def load_script() -> ModuleType:
    """The probe script as a module."""
    path = REPOSITORY / "scripts" / "evidence" / "abstract_sources_probe.py"
    spec = importlib.util.spec_from_file_location("abstract_sources_probe_script", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["abstract_sources_probe_script"] = module
    spec.loader.exec_module(module)
    return module


script = load_script()


def probed(
    publisher: str, decade: int, found: dict[str, bool], doi: str | None = "10.1/x"
) -> object:
    return script.ProbedWork("ai", decade, publisher, doi, None, found)


def test_a_text_is_an_abstract_from_200_characters() -> None:
    assert script.is_abstract("a" * 200)
    assert not script.is_abstract("a" * 199)
    assert not script.is_abstract("  " + "a" * 199 + "  ")
    assert not script.is_abstract(None)


def test_the_counts_keep_asked_apart_from_found_and_count_a_work_once_anywhere() -> None:
    works = [
        probed("Elsevier BV", 2010, {"crossref": False, "pubmed": True, "europe_pmc": True}),
        probed("Elsevier BV", 2010, {"crossref": False, "semantic_scholar": False}),
        probed("any publisher", 1980, {}, doi=None),
    ]

    summary = script.summarize(works)

    assert summary["all"] == {
        "works": 3,
        "with_doi": 2,
        "asked": {"crossref": 2, "pubmed": 1, "europe_pmc": 1, "semantic_scholar": 1},
        "with_abstract": {"crossref": 0, "pubmed": 1, "europe_pmc": 1, "semantic_scholar": 0},
        "with_abstract_anywhere": 1,
    }
    assert summary["by_publisher"]["Elsevier BV"]["works"] == 2
    assert summary["by_publisher"]["any publisher"]["with_doi"] == 0
    assert set(summary["by_decade"]) == {"1980", "2010"}
    assert summary["by_field"]["ai"]["with_abstract_anywhere"] == 1


def test_the_printed_lines_name_each_group_and_source() -> None:
    summary = script.summarize([probed("Elsevier BV", 2010, {"crossref": True})])

    text = script.render(summary)

    assert "== by publisher" in text
    assert "Elsevier BV: 1 works, 1 with a DOI, 1 with an abstract somewhere" in text
    assert "crossref 1/1" in text
