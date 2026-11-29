"""Carry out an approved download plan (decision agenda 4.8; docs/preprocessing_phase.md, step 8).

Not a stage: like the regular samples it runs by hand once, and its trees are registered with
``dvc add``. Each planned cell is downloaded unless it is already written, so a run stopped by the
daily credit budget resumes where it stopped. The run's manifest records, per cell, each period's
OpenAlex total, the works asked for and received, whether the whole set was taken, the requests
made and the seed. Cells are named by their word's token, so no file or line names a held-out word.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

from interpretant.catalog.download_plans import DownloadRow
from interpretant.catalog.downloads import (
    DownloadRoots,
    has_download_cell,
    save_download_cell,
    save_download_manifest,
)
from interpretant.catalog.raw import RawCell
from interpretant.catalog.words import Word
from interpretant.corpus.openalex import BudgetExhaustedError
from interpretant.corpus.word_downloads import DownloadClient, build_periods, fetch_word_cell
from interpretant.pipelines.progress import SILENT, Progress

# The downloads' sampling seed (step 8; the regular samples used 42)
DOWNLOAD_SEED = 20261412


@dataclass(frozen=True)
class DownloadResult:
    """What a run did: cells written now and before, works, and whether the budget ran out."""

    written: int
    already_written: int
    works: int
    budget_exhausted: bool


def download_plan(
    plan: str,
    rows: Sequence[DownloadRow],
    words: Sequence[Word],
    client: DownloadClient,
    roots: DownloadRoots,
    *,
    fetched: date,
    limit: int | None = None,
    progress: Progress = SILENT,
) -> DownloadResult:
    """Download every planned cell not yet written, then write the run's manifest.

    ``plan`` names the manifest (the plan file's stem); ``limit`` caps each period's sample in a
    trial. A spent daily budget ends the run after the manifest is written.
    """
    by_lemma = {word.lemma: word for word in words}
    cells: list[dict[str, Any]] = []
    written = already = works = 0
    exhausted = False
    progress.stage("downloading", total=len(rows))
    for row in rows:
        token = by_lemma[row.word].download_token
        cell = RawCell(row.field, row.decade, token)
        if has_download_cell(roots, cell):
            already += 1
            progress.advance()
            continue
        try:
            fetch = fetch_word_cell(
                client,
                row.word,
                build_periods(row.field, row.decade, row.by),
                sample=row.sample,
                seed=DOWNLOAD_SEED,
                fetched=fetched,
                limit=limit,
            )
        except BudgetExhaustedError:
            exhausted = True
            break
        save_download_cell(roots, cell, fetch.works, fetch.metadata)
        written += 1
        works += len(fetch.works)
        cells.append(
            {
                "token": token,
                "field": row.field,
                "decade": row.decade,
                "by": row.by,
                "works": len(fetch.works),
                "periods": [
                    {
                        "period": period.period,
                        "total": period.total,
                        "asked": period.asked,
                        "received": period.received,
                        "whole_set": period.whole_set,
                    }
                    for period in fetch.periods
                ],
            }
        )
        progress.advance()
    save_download_manifest(
        roots,
        plan,
        {
            "plan": plan,
            "seed": DOWNLOAD_SEED,
            "fetched": fetched.isoformat(),
            "limit": limit,
            "written": written,
            "already_written": already,
            "budget_exhausted": exhausted,
            "cells": cells,
        },
    )
    return DownloadResult(
        written=written, already_written=already, works=works, budget_exhausted=exhausted
    )
