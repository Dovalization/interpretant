"""Synthetic records behind drawn usages for the junk gate's tests, written into a catalog.

Each record is an abstract of three sentences, prose or junk, whose middle sentence holds the
drawn usages: *attention* (a development word) and, for some records, *network* (a held-out word
under a sealed name). A junk record's middle sentence is a run-on list with OCR damage. Both
decision models score every record: a junk record high and a prose record low, with a little
noise of its own. A word download is a part of its own, holding *attention*'s usages alone.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from interpretant.catalog.abstracts import save_abstracts
from interpretant.catalog.config import CatalogConfig
from interpretant.catalog.junk_gate import JunkLabel
from interpretant.catalog.record_decisions import PASSES, save_decision_part
from interpretant.catalog.schemas import OPENALEX_WORKS_COLUMNS
from interpretant.catalog.staging import save_staging_table
from interpretant.catalog.usages import USAGES_COLUMNS, save_usages
from interpretant.usages.identifiers import build_content_key, build_draw_key
from tests.abstracts_tables import abstract_row, abstracts_table

SEALED = "held-out:0123456789ab"
PROSE = [
    "We study attention in network models.",
    "Attention improves recall in every network we tried.",
    "The results hold across several datasets and tasks.",
]
JUNK = [
    "CONTENTS OF VOLUME 3.",
    "Attention tbe qnick brovvn wvrds.-Index of every network.-Errata",
    "Notes 1-12.",
]


@dataclass(frozen=True)
class SyntheticRecord:
    """One record: its work number, year, kind, whether it holds *network*, and its fields."""

    number: int
    year: int
    is_junk: bool
    has_network: bool
    fields: tuple[str, ...] = ("ai",)


def work_id(number: int) -> str:
    return f"https://openalex.org/W{number}"


def write_words(catalog: CatalogConfig) -> None:
    """*attention* among the development words, *network* held out under its sealed name."""
    catalog.words.path.parent.mkdir(parents=True, exist_ok=True)
    catalog.words.path.write_text("lemma\tpos\tmatch\nattention\tNOUN|PROPN\tlemma\n")
    catalog.held_out_words.path.write_text(
        f"lemma\tpos\tmatch\tsealed_name\nnetwork\tNOUN\tlemma\t{SEALED}\n"
    )


def build_abstract(record: SyntheticRecord) -> dict[str, Any]:
    return abstract_row(
        record.number,
        JUNK if record.is_junk else PROSE,
        year=record.year,
        fields=list(record.fields),
    )


def build_usage(abstract: dict[str, Any], word: str) -> dict[str, Any]:
    """The drawn usage of ``word`` in the abstract's middle sentence."""
    text, sentence = abstract["text"], abstract["sentences"][1]
    form = "Attention" if word == "attention" else word
    start = text.index(form, sentence["start"])
    end = start + len(word)
    content_key = build_content_key(
        text[sentence["start"] : sentence["end"]],
        start - sentence["start"],
        end - sentence["start"],
    )
    return {
        "work_id": abstract["work_id"],
        "word": word,
        "content_key": content_key,
        "draw_key": build_draw_key(1, abstract["work_id"], word, content_key),
        "sentence_number": 1,
        "sentence_start": sentence["start"],
        "sentence_end": sentence["end"],
        "target_start": start,
        "target_end": end,
        "compound": None,
        "position": None,
        "pos": "NOUN",
        "tag": "NN",
        "morph": "Number=Sing",
        "lemma": word,
        "entity": None,
        "static_token": word,
        "sentence_word_count": 8,
        "sentence_language": "en",
        "sentence_confidence": 0.99,
        "sentence_exclusion": None,
        "inside_name": False,
        "in_scope": True,
        "drawn": True,
        "model": "en_core_web_sm",
        "windowed": False,
        "role": "head",
        "capitalised": False,
        "mention": False,
        "list_like": False,
        "copy_of": None,
    }


def build_probability(record: SyntheticRecord, pass_name: str) -> float:
    """A decision model's probability that the record is not its own prose: 0.8 to 0.95 for junk,
    0.05 to 0.2 for prose, drawn from the record's number and the pass."""
    generator = np.random.default_rng([record.number, PASSES.index(pass_name)])
    return float((0.8 if record.is_junk else 0.05) + 0.15 * generator.random())


def write_records(
    catalog: CatalogConfig, records: Sequence[SyntheticRecord]
) -> dict[tuple[int, str], dict[str, Any]]:
    """Write the records' parts (abstracts and usages), both models' scores and their sources.

    A record's source is an ISSN-L for most, a source name for every seventh and nothing for
    every eleventh. Returns each drawn usage by work number and word.
    """
    usages_by_record: dict[tuple[int, str], dict[str, Any]] = {}
    decades = sorted({record.year - record.year % 10 for record in records})
    for decade in decades:
        part = f"ai_{decade}"
        in_part = [record for record in records if record.year - record.year % 10 == decade]
        abstracts, usages = [], []
        for record in in_part:
            abstract = build_abstract(record)
            abstracts.append(abstract)
            for word in ("attention", "network") if record.has_network else ("attention",):
                usage = build_usage(abstract, word)
                usages.append(usage)
                usages_by_record[record.number, word] = usage
        save_abstracts(catalog, abstracts_table(abstracts), part)
        save_usages(catalog, pl.DataFrame(usages, schema=USAGES_COLUMNS), part)
    for pass_name in PASSES:
        scores = pl.DataFrame(
            {
                "work_id": [work_id(record.number) for record in records],
                "probability": [build_probability(record, pass_name) for record in records],
            }
        )
        save_decision_part(catalog.record_decisions.path, pass_name, scores)
    save_staging_table(catalog, "openalex", build_sources(records))
    return usages_by_record


def write_download(
    catalog: CatalogConfig,
    records: Sequence[SyntheticRecord],
    *,
    part: str,
    scored: Collection[int],
) -> dict[int, dict[str, Any]]:
    """Write a download of *attention* as the part ``part``, such as ``ai_2000.attention``.

    The part holds the records' abstracts and their drawn usages of *attention* alone. Both
    models' scores are added for the records numbered in ``scored``: a record that is also a
    regular one has its scores already. Returns each drawn usage by work number.
    """
    token = part.partition(".")[2]
    abstracts = [build_abstract(record) | {"source": f"download:{token}"} for record in records]
    usages = [build_usage(abstract, "attention") for abstract in abstracts]
    save_abstracts(catalog, abstracts_table(abstracts), part)
    save_usages(catalog, pl.DataFrame(usages, schema=USAGES_COLUMNS), part)
    new = [record for record in records if record.number in scored]
    for pass_name in PASSES if new else ():
        scores = pl.DataFrame(
            {
                "work_id": [work_id(record.number) for record in new],
                "probability": [build_probability(record, pass_name) for record in new],
            }
        )
        save_decision_part(catalog.record_decisions.path, pass_name, scores)
    return {record.number: usage for record, usage in zip(records, usages, strict=True)}


def build_sources(records: Sequence[SyntheticRecord]) -> pl.DataFrame:
    rows = [
        {
            "work_id": work_id(record.number),
            "issn_l": None
            if record.number % 7 == 0 or record.number % 11 == 0
            else f"0000-{record.number % 25:04d}",
            "source_name": f"Journal {record.number % 5}"
            if record.number % 7 == 0 and record.number % 11 != 0
            else None,
        }
        for record in records
    ]
    return pl.DataFrame(rows, schema=OPENALEX_WORKS_COLUMNS)


def build_label(
    usage: dict[str, Any],
    item_set: str,
    *,
    decade: int,
    verdict: str,
    sentence: str = "own",
    damaged: str = "no",
) -> JunkLabel:
    """A label on a drawn usage of the decade's part, its word by its reported name."""
    return JunkLabel(
        set=item_set,
        stratum="list_like" if item_set == "enrichment" else None,
        work_id=usage["work_id"],
        part=f"ai_{decade}",
        decade=decade,
        word=SEALED if usage["word"] == "network" else usage["word"],
        content_key=usage["content_key"],
        verdict=verdict,
        kind="contents_or_list" if verdict == "junk" else "none",
        sentence=sentence,
        damaged=damaged,
    )
