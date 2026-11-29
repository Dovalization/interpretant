"""Draft the held-out comparisons from the held-out evidence and the usable usages (step 8).

The rule (the author, 2026-11-28; docs/preprocessing_phase.md, step 8):

- **A change** compares the decade before its arrival decade with the arrival decade, the rule of
  50 the set was built on (docs/held_out.md). Its field is the evidence field with the most usable
  usages in the smaller of the two periods.
- **A stable word** takes the pair of adjacent decades and the evidence field with the most usable
  usages in the smaller period.

A tie goes to more usages over both periods, then to the later pair, then to the first field in
the corpus's order. A comparison is flagged when its arrival decade has no decade before it in the
corpus (the check then refuses it), or when its smaller period holds fewer than 50 usable usages.

It writes ``curated/held_out_comparisons.tsv`` (tracked by DVC, never git) and prints only sealed
names, fields, decades, counts and flags, so no output names a held-out word. It refuses to replace
an existing file without ``--replace``. Run on the runner from the repository root, after
``count-usable-usages``: ``python scripts/review/draft_held_out_comparisons.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

from interpretant.catalog.comparisons import (
    COLUMNS,
    Comparison,
    build_comparison_id,
    check_comparisons,
)
from interpretant.catalog.config import CatalogConfig, read_catalog
from interpretant.catalog.gap_report_tables import load_usable_usages
from interpretant.catalog.words import Word, load_words
from interpretant.pipelines.params import CorpusSelection
from interpretant.usages.usable_usages import sum_by_decade

# The evidence names fields in words; the corpus by code
FIELD_CODES = {
    "artificial intelligence": "ai",
    "cognitive psychology": "cogpsych",
    "communication": "communication",
    "computer science": "compsci",
    "human-computer interaction": "hci",
    "history and philosophy of science": "histphilsci",
    "linguistics": "linguistics",
    "neuroscience": "neuroscience",
    "philosophy": "philosophy",
    "psychology": "psychology",
    "sociology": "sociology",
}
# The rule of 50: a period needs at least this many usages
RULE_OF_FIFTY = 50
HEADER = """\
# The held-out comparisons (decision agenda 4.7 and 6.2; docs/preprocessing_phase.md, step 8),
# drafted by scripts/review/draft_held_out_comparisons.py from curated/held_out_evidence.jsonl and
# the usable usages, by the author's rule of 2026-11-28. Tracked by DVC with the held-out words;
# never committed to git. Columns as in curated/comparisons.tsv.
"""
# Counts of usable usages by (lemma, field code, decade)
Counts = Mapping[tuple[str, str, int], int]


@dataclass(frozen=True)
class Draft:
    """One drafted comparison, its two periods' usable usages and its flags."""

    comparison: Comparison
    usages: tuple[int, int]
    flags: tuple[str, ...] = field(default=())


def draft_comparison(
    record: Mapping[str, Any],
    word: Word,
    counts: Counts,
    *,
    fields: Sequence[str],
    decades: Sequence[int],
) -> Draft:
    """One held-out word's comparison by the rule.

    Raises:
        ValueError: if the record names a field the corpus does not have, or a change has no
            arrival decade.
    """
    unknown = [name for name in record["field"] if FIELD_CODES.get(name) not in fields]
    if unknown:
        raise ValueError(f"{word.reported_name}: fields not in the corpus: {unknown}")
    candidates = [
        code for code in fields if code in {FIELD_CODES[name] for name in record["field"]}
    ]
    if record["kind"] == "change":
        arrival = record["arrival_decade"]
        if arrival is None:
            raise ValueError(f"{word.reported_name}: a change with no arrival decade")
        pairs = [(arrival - 10, arrival)]
        purpose, evidence = "held_out_change", f"arrival {arrival}"
    else:
        pairs = list(pairwise(decades))
        purpose, evidence = "held_out_stable", "stable"

    def usages(code: str, pair: tuple[int, int]) -> tuple[int, int]:
        return counts.get((word.lemma, code, pair[0]), 0), counts.get(
            (word.lemma, code, pair[1]), 0
        )

    def rank(option: tuple[int, int, str, tuple[int, int]]) -> tuple[int, int, int, int]:
        position, pair_position, code, pair = option
        early, late = usages(code, pair)
        return min(early, late), early + late, pair_position, -position

    options = [
        (position, pair_position, code, pair)
        for position, code in enumerate(candidates)
        for pair_position, pair in enumerate(pairs)
    ]
    _, _, code, pair = max(options, key=rank)
    early, late = usages(code, pair)
    flags = []
    if pair[0] not in decades:
        flags.append("no decade before the arrival")
    if min(early, late) < RULE_OF_FIFTY:
        flags.append(f"under {RULE_OF_FIFTY} usable usages in a period")
    comparison = Comparison(
        comparison=build_comparison_id(word.reported_name, code, pair[0]),
        target=word.lemma,
        field=code,
        early=pair[0],
        late=pair[1],
        purpose=purpose,
        evidence=evidence,
    )
    return Draft(comparison=comparison, usages=(early, late), flags=tuple(flags))


def draft_comparisons(
    records: Sequence[Mapping[str, Any]],
    words: Sequence[Word],
    counts: Counts,
    *,
    fields: Sequence[str],
    decades: Sequence[int],
) -> list[Draft]:
    """Every held-out word's comparison, in the evidence's order.

    Raises:
        ValueError: if a record's word is not a held-out word of the table, or a held-out word has
            no record.
    """
    held_out = {word.lemma: word for word in words if word.held_out}
    named = [record["lemma"] for record in records]
    if set(named) != set(held_out) or len(named) != len(set(named)):
        raise ValueError("the evidence and the held-out words do not name the same words once")
    return [
        draft_comparison(record, held_out[record["lemma"]], counts, fields=fields, decades=decades)
        for record in records
    ]


def render_table(drafts: Sequence[Draft]) -> str:
    """The file: its header comments, its columns and one row per comparison."""
    rows = [
        "\t".join(str(getattr(draft.comparison, column)) for column in COLUMNS) for draft in drafts
    ]
    return HEADER + "\t".join(COLUMNS) + "\n" + "".join(f"{row}\n" for row in rows)


def describe(drafts: Sequence[Draft], words: Sequence[Word]) -> str:
    """The drafts by sealed name, for the console: no lemma appears."""
    names = {word.lemma: word.reported_name for word in words}
    lines = [
        f"{names[draft.comparison.target]} {draft.comparison.purpose} {draft.comparison.field} "
        f"{draft.comparison.early}-{draft.comparison.late}: {draft.usages[0]} / {draft.usages[1]}"
        + (f"  FLAG: {'; '.join(draft.flags)}" if draft.flags else "")
        for draft in drafts
    ]
    flagged = sum(bool(draft.flags) for draft in drafts)
    return "\n".join([*lines, f"{len(drafts)} comparisons drafted, {flagged} flagged"])


def load_counts(catalog: CatalogConfig) -> dict[tuple[str, str, int], int]:
    """The usable usages by lemma, field and decade."""
    by_decade = sum_by_decade(load_usable_usages(catalog))
    return {(word, code, decade): usable for word, code, decade, usable, _ in by_decade.iter_rows()}


def main() -> None:
    """Draft the comparisons, check them with the development ones, write and describe them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--replace", action="store_true", help="replace an existing file")
    options = parser.parse_args()
    catalog = read_catalog()
    target = catalog.held_out_comparisons.path
    if target.exists() and not options.replace:
        raise SystemExit(f"{target} exists: pass --replace to draft it again")
    corpus = CorpusSelection()
    words = load_words(catalog)
    records = [
        json.loads(line)
        for line in catalog.held_out_evidence.path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    drafts = draft_comparisons(
        records,
        words,
        load_counts(catalog),
        fields=list(corpus.fields),
        decades=list(corpus.decades),
    )
    sys.stdout.write(describe(drafts, words) + "\n")
    check_comparisons(
        [draft.comparison for draft in drafts], words, fields=corpus.fields, decades=corpus.decades
    )
    Path(target).write_text(render_table(drafts), encoding="utf-8")


if __name__ == "__main__":
    main()
