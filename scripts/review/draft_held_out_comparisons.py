"""Draft the held-out comparisons from the held-out evidence and the usage pools (step 8).

The rule (the author, 2026-11-29; docs/preprocessing_phase.md, step 8):

- **A change** compares all the corpus's decades before its arrival decade with the arrival decade
  onward, over all fields: the periods of the rule of 50 the set was built on (docs/held_out.md).
  Its n, the usages drawn per period, is its smaller period's usage pool, at most the cap
  (``report_gaps.n_per_period``) and at least the held-out floor (``report_gaps.held_out_floor``).
- **A stable word** takes one measurable change's two periods and its n, or its own smaller
  period's pool if that is lower, so both groups are measured the same way. The measurable changes
  are sorted by arrival decade, then sealed name; the stable words by
  ``sha256("<MIRROR_SEED>:<sealed name>")``; the i-th stable word takes the change at position i
  modulo the number of measurable changes.

A comparison is flagged as not measurable when a period's pool is under the floor: its n is then
the floor, and the gap report shows the period short of it.

It writes ``curated/held_out_comparisons.tsv`` (tracked by DVC, never git) and prints only sealed
names, periods, pools, n and flags, so no output names a held-out word. It refuses to replace an
existing file without ``--replace``. Run on the runner from the repository root, after
``count-usage-pools``: ``python scripts/review/draft_held_out_comparisons.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from interpretant.catalog.comparisons import (
    ALL_FIELDS,
    COLUMNS,
    Comparison,
    Period,
    build_comparison_id,
    check_comparisons,
)
from interpretant.catalog.config import CatalogConfig, read_catalog
from interpretant.catalog.gap_report_tables import load_usage_pools
from interpretant.catalog.words import Word, load_words
from interpretant.pipelines.params import CorpusSelection, ReportGapsSettings
from interpretant.usages.usage_pools import sum_by_decade

# The seed of the order in which the stable words take the changes' periods
MIRROR_SEED = 20261413
HEADER = """\
# The held-out comparisons (decision agenda 4.7 and 6.2; docs/preprocessing_phase.md, step 8),
# drafted by scripts/review/draft_held_out_comparisons.py from curated/held_out_evidence.jsonl and
# the usage pools, by the author's rule of 2026-11-29: a change compares all the decades before its
# arrival with the arrival decade onward, over all fields; a stable word takes a change's periods
# and n. Tracked by DVC with the held-out words; never committed to git. Columns as in
# curated/comparisons.tsv.
"""
# The usage pools by (lemma, field code, decade)
Counts = Mapping[tuple[str, str, int], int]


@dataclass(frozen=True)
class Draft:
    """One drafted comparison, its two periods' pools and its flags."""

    comparison: Comparison
    pools: tuple[int, int]
    flags: tuple[str, ...] = field(default=())


@dataclass(frozen=True)
class Sizes:
    """The held-out comparisons' floor and cap on n, and the corpus's fields."""

    floor: int
    cap: int
    fields: Sequence[str]


def split_periods(arrival: int, decades: Sequence[int]) -> tuple[Period, Period]:
    """The corpus's decades before an arrival decade, and the arrival decade onward.

    Raises:
        ValueError: if the arrival is not a decade of the corpus, or no decade comes before it.
    """
    before = [decade for decade in decades if decade < arrival]
    if arrival not in decades or not before:
        raise ValueError(f"an arrival in {arrival} has no period before it in the corpus")
    return Period(first=before[0], last=before[-1]), Period(first=arrival, last=decades[-1])


def draft_comparison(
    word: Word,
    periods: tuple[Period, Period],
    counts: Counts,
    sizes: Sizes,
    *,
    purpose: str,
    evidence: str,
    most: int,
) -> Draft:
    """One held-out word's comparison over two periods and all fields.

    Its n is the smaller period's pool, at most ``most`` and at least the floor; a pool under the
    floor flags it.
    """
    early, late = periods
    early_pool, late_pool = (
        sum(
            counts.get((word.lemma, code, decade), 0)
            for code in sizes.fields
            for decade in period.decades
        )
        for period in periods
    )
    comparison = Comparison.model_validate(
        {
            "comparison": build_comparison_id(word.reported_name, ALL_FIELDS, early.last),
            "target": word.lemma,
            "field": ALL_FIELDS,
            "early": early,
            "late": late,
            "n": max(sizes.floor, min(most, early_pool, late_pool)),
            "purpose": purpose,
            "evidence": evidence,
        }
    )
    measurable = min(early_pool, late_pool) >= sizes.floor
    flags = () if measurable else (f"a period's pool is under {sizes.floor}: not measurable",)
    return Draft(comparison=comparison, pools=(early_pool, late_pool), flags=flags)


def draft_comparisons(
    records: Sequence[Mapping[str, Any]],
    words: Sequence[Word],
    counts: Counts,
    *,
    decades: Sequence[int],
    sizes: Sizes,
) -> list[Draft]:
    """Every held-out word's comparison, in the evidence's order.

    Raises:
        ValueError: if a record's word is not a held-out word of the table, a held-out word has no
            record, a change has no arrival decade or no period before it, or no change is
            measurable for the stable words to mirror.
    """
    held_out = {word.lemma: word for word in words if word.held_out}
    named = [record["lemma"] for record in records]
    if set(named) != set(held_out) or len(named) != len(set(named)):
        raise ValueError("the evidence and the held-out words do not name the same words once")
    changes = {
        record["lemma"]: _draft_change(record, held_out[record["lemma"]], counts, decades, sizes)
        for record in records
        if record["kind"] == "change"
    }
    measurable = sorted(
        (draft for draft in changes.values() if not draft.flags),
        key=lambda draft: (
            draft.comparison.late.first,
            held_out[draft.comparison.target].reported_name,
        ),
    )
    stable_words = sorted(
        (held_out[lemma] for lemma in named if lemma not in changes), key=_mirror_order
    )
    if stable_words and not measurable:
        raise ValueError("no change is measurable for the stable words to mirror")
    stable = {
        word.lemma: _draft_stable(word, measurable[position % len(measurable)], counts, sizes)
        for position, word in enumerate(stable_words)
    }
    drafts = changes | stable
    return [drafts[lemma] for lemma in named]


def _draft_change(
    record: Mapping[str, Any], word: Word, counts: Counts, decades: Sequence[int], sizes: Sizes
) -> Draft:
    arrival = record["arrival_decade"]
    if arrival is None:
        raise ValueError(f"{word.reported_name}: a change with no arrival decade")
    try:
        periods = split_periods(arrival, decades)
    except ValueError as exc:
        raise ValueError(f"{word.reported_name}: {exc}") from exc
    return draft_comparison(
        word,
        periods,
        counts,
        sizes,
        purpose="held_out_change",
        evidence=f"arrival {arrival}",
        most=sizes.cap,
    )


def _draft_stable(word: Word, mirrored: Draft, counts: Counts, sizes: Sizes) -> Draft:
    change = mirrored.comparison
    return draft_comparison(
        word,
        (change.early, change.late),
        counts,
        sizes,
        purpose="held_out_stable",
        evidence=f"stable; periods and n of {change.comparison}",
        most=change.n,
    )


def _mirror_order(word: Word) -> str:
    return hashlib.sha256(f"{MIRROR_SEED}:{word.reported_name}".encode()).hexdigest()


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
        f"{names[draft.comparison.target]} {draft.comparison.purpose} "
        f"{draft.comparison.early} | {draft.comparison.late}: pools {draft.pools[0]} / "
        f"{draft.pools[1]}, n {draft.comparison.n}; {draft.comparison.evidence}"
        + (f"  FLAG: {'; '.join(draft.flags)}" if draft.flags else "")
        for draft in drafts
    ]
    flagged = sum(bool(draft.flags) for draft in drafts)
    return "\n".join([*lines, f"{len(drafts)} comparisons drafted, {flagged} flagged"])


def load_counts(catalog: CatalogConfig) -> dict[tuple[str, str, int], int]:
    """The usage pools by lemma, field and decade."""
    by_decade = sum_by_decade(load_usage_pools(catalog))
    return {(word, code, decade): pool for word, code, decade, pool, _ in by_decade.iter_rows()}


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
    settings = ReportGapsSettings()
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
        decades=list(corpus.decades),
        sizes=Sizes(
            floor=settings.held_out_floor, cap=settings.n_per_period, fields=list(corpus.fields)
        ),
    )
    sys.stdout.write(describe(drafts, words) + "\n")
    check_comparisons(
        [draft.comparison for draft in drafts], words, fields=corpus.fields, decades=corpus.decades
    )
    Path(target).write_text(render_table(drafts), encoding="utf-8")


if __name__ == "__main__":
    main()
