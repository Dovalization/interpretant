"""Measure a download trial's yield (decision agenda 4.8; docs/preprocessing_phase.md, step 8).

A trial downloads a few hundred works per cell into its own folder (``interpretant
download-abstracts --plan FILE --limit N --out FOLDER``). For each of its cells this script reports
what a download plan needs to size its samples:

- **OpenAlex's total** of matching works and the works received (the trial's manifest).
- **The share with the form:** the trial's works whose abstract holds the word's form. OpenAlex's
  search is stemmed, so some works hold only a related form (*have* for *having*).
- **The pooled share:** in the regular cell of the same field and decade, the works holding the
  form that give a usage to the word's pool, so the matching, the cleaning, the junk gate and the
  damage detector are all counted.
- **The yield,** their product: pooled usages per downloaded work. And the works a pool of
  ``--target`` usages needs, with a margin, or every matching work when fewer exist.
- **The overlap:** the trial's works already in the regular cell, and how many differ in text.

It reports development words by name, so it refuses a held-out word's cell. It prints and writes
nothing else. Run on the runner from the repository root:
``python scripts/evidence/download_trial.py --trial FOLDER``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from interpretant.catalog.abstracts import abstracts_parts, load_abstracts_part
from interpretant.catalog.config import CatalogConfig, read_catalog
from interpretant.catalog.downloads import DownloadRoots, load_download_cell
from interpretant.catalog.junk_gate_tables import load_junk_exclusions
from interpretant.catalog.parts import REGULAR_SOURCE, parse_part
from interpretant.catalog.raw import MANIFESTS, RawCell, load_raw_cell
from interpretant.catalog.usage_damage import USAGE_KEY, load_usage_damage_scores
from interpretant.catalog.usages import load_usages_part
from interpretant.catalog.words import Word, load_words

# The sample is the target divided by the yield, with this margin (step 8)
MARGIN = 1.25


@dataclass(frozen=True)
class CellTrial:
    """One trial cell's counts: the trial's works, and the regular cell's works with the form."""

    word: str
    field: str
    decade: int
    total: int
    received: int
    with_form: int
    regular_with_form: int
    regular_pooled: int
    in_regular: int
    differing: int

    @property
    def form_share(self) -> float:
        """The share of the trial's works whose abstract holds the form."""
        return self.with_form / self.received if self.received else 0.0

    @property
    def pooled_share(self) -> float:
        """The share of the regular works with the form that give a usage to the pool."""
        return self.regular_pooled / self.regular_with_form if self.regular_with_form else 0.0

    @property
    def usage_yield(self) -> float:
        """Pooled usages per downloaded work."""
        return self.form_share * self.pooled_share


def build_form_pattern(word: Word) -> re.Pattern[str]:
    """The word's form as a whole word in any case; a lemma match takes its plural too."""
    ending = "" if word.match == "form" else "(?:s|es)?"
    return re.compile(rf"\b{re.escape(word.lemma)}{ending}\b", re.IGNORECASE)


def measure_cell(
    cell: RawCell,
    word: Word,
    trial: Mapping[str, str],
    regular: Mapping[str, str],
    pooled: Collection[str],
    *,
    total: int,
) -> CellTrial:
    """One trial cell's counts.

    ``trial`` and ``regular`` map each work of the trial's cell and of the regular cell to its
    abstract; ``pooled`` holds the regular works that give a usage to the word's pool.
    """
    pattern = build_form_pattern(word)
    regular_with_form = [work for work, text in regular.items() if pattern.search(text)]
    shared = [work for work in trial if work in regular]
    return CellTrial(
        word=word.lemma,
        field=cell.field,
        decade=cell.decade,
        total=total,
        received=len(trial),
        with_form=sum(1 for text in trial.values() if pattern.search(text)),
        regular_with_form=len(regular_with_form),
        regular_pooled=sum(1 for work in regular_with_form if work in pooled),
        in_regular=len(shared),
        differing=sum(1 for work in shared if trial[work] != regular[work]),
    )


def count_works_needed(target: int, usage_yield: float, total: int) -> int:
    """The works to download for a pool of ``target`` usages, with the margin, at most ``total``.

    With no yield, every matching work.
    """
    if usage_yield <= 0:
        return total
    return min(total, math.ceil(target / usage_yield * MARGIN))


def find_pooled_works(
    catalog: CatalogConfig, word: str, decade: int, exclusions: pl.DataFrame, damage: pl.DataFrame
) -> set[str]:
    """The regular works of a decade that give a usage to the word's pool (``usages.usage_pools``).

    Every regular part of the decade is read: a work sampled for several fields is kept in the
    part of its first field.
    """
    works: set[str] = set()
    parts = [name for name in abstracts_parts(catalog) if parse_part(name).decade == decade]
    for part in parts:
        kept = load_abstracts_part(catalog, part, ["work_id", "source", "dropped_reason"]).filter(
            pl.col("dropped_reason").is_null() & (pl.col("source") == REGULAR_SOURCE)
        )
        drawn = load_usages_part(catalog, part, [*USAGE_KEY, "drawn"]).filter(
            pl.col("drawn") & (pl.col("word") == word)
        )
        pooled = (
            drawn.join(kept, on="work_id", how="semi")
            .join(exclusions.select("work_id", "word"), on=["work_id", "word"], how="anti")
            .join(damage.filter(~pl.col("ocr_heavy")).select(USAGE_KEY), on=USAGE_KEY, how="semi")
        )
        works.update(pooled["work_id"])
    return works


def render(trials: list[CellTrial], target: int) -> str:
    """The trial's cells as a table, one row per cell."""
    header = (
        "word | field | decade | OpenAlex total | received | with the form | pooled share | "
        f"yield | works for {target} | in the regular cell | differing"
    )
    rows = [
        f"{trial.word} | {trial.field} | {trial.decade} | {trial.total:,} | {trial.received} | "
        f"{trial.form_share:.1%} | {trial.pooled_share:.1%} "
        f"({trial.regular_pooled}/{trial.regular_with_form}) | {trial.usage_yield:.3f} | "
        f"{count_works_needed(target, trial.usage_yield, trial.total):,} | {trial.in_regular} | "
        f"{trial.differing}"
        for trial in trials
    ]
    return "\n".join([header, *rows])


def main() -> None:
    """Read the trial's manifest and cells, measure each cell and print the table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trial", type=Path, required=True, help="the trial's --out folder")
    parser.add_argument("--target", type=int, default=500, help="the pool a cell aims at")
    options = parser.parse_args()
    roots = DownloadRoots(options.trial / "raw", options.trial / "metadata")
    manifests = sorted((roots.raw / MANIFESTS).glob("*.json"))
    if len(manifests) != 1:
        raise SystemExit(f"expected one manifest under {roots.raw / MANIFESTS}")
    catalog = read_catalog()
    by_token = {word.download_token: word for word in load_words(catalog)}
    exclusions = load_junk_exclusions(catalog)
    damage = load_usage_damage_scores(catalog).select(*USAGE_KEY, "ocr_heavy")
    trials = []
    for entry in json.loads(manifests[0].read_text(encoding="utf-8"))["cells"]:
        word = by_token[entry["token"]]
        if word.held_out:
            raise SystemExit("a held-out word's cell: this script names the words it reports")
        cell = RawCell(entry["field"], entry["decade"], entry["token"])
        regular_cell = RawCell(cell.field, cell.decade)
        trials.append(
            measure_cell(
                cell,
                word,
                {work.work_id: work.text for work in load_download_cell(roots, cell)},
                {work.work_id: work.text for work in load_raw_cell(catalog, regular_cell)},
                find_pooled_works(catalog, word.lemma, cell.decade, exclusions, damage),
                total=sum(period["total"] for period in entry["periods"]),
            )
        )
    sys.stdout.write(render(trials, options.target) + "\n")


if __name__ == "__main__":
    main()
