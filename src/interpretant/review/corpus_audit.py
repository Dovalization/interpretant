"""The corpus audit's measures (inference step I1; docs/corpus_audit.md, binding).

Metadata and counts only. A work's journal is its source's ISSN-L, else its source's name, else
none. A journal is present in a period when the kept regular works of the period's cells hold one
of its works (every field's cells, for a comparison over all fields); its home fields are those at
least a quarter of its kept regular works list, and a work is at home when its journal has its
cell's field among them. For a comparison over all fields, a work is at home when its journal has
any of the work's fields among them.

For each comparison period: the pool (the usages ``usages.usage_pools`` pools, each once), its
mix of journals and publishers, the re-cut pool (usages from journals present in both periods),
the share at home, the share from open-access works, and the topic classifier's score. For each
comparison: the divergence of the two periods' mixes, the change in the share at home, and whether
it keeps its sample under the bar that sizes Track B. For each download cell: the download against
the regular cell of its field and decade. A comparison appears by its id and a download by its
token, so no output names a held-out word.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from scipy.spatial.distance import jensenshannon

from interpretant.catalog.comparisons import Comparison, Period
from interpretant.catalog.corpus_audit_tables import (
    AUDIT_COMPARISONS_COLUMNS,
    AUDIT_DOWNLOAD_TYPES_COLUMNS,
    AUDIT_DOWNLOAD_YEARS_COLUMNS,
    AUDIT_DOWNLOADS_COLUMNS,
    AUDIT_PERIODS_COLUMNS,
)
from interpretant.catalog.parts import ALL_FIELDS

TOP_JOURNALS = 5
RECUT = "recut"
NEW_SAMPLE = "new_sample"
# The years of a decade's first half, against which its second half is set
_HALF_DECADE = 5


@dataclass(frozen=True)
class AuditThresholds:
    """The bar that sizes Track B and the flags (docs/corpus_audit.md; ``params.yaml``).

    ``development_minimum`` and ``held_out_minimum`` are the re-cut usages a comparison keeps in
    both periods to keep its sample; ``held_out_minimum`` is also the held-out floor that makes a
    held-out comparison measurable. ``development_to_keep`` and ``held_out_to_keep`` are how many
    must keep it for a re-cut. Shares are 0 to 1.
    """

    development_minimum: int
    held_out_minimum: int
    development_to_keep: int
    held_out_to_keep: int
    home_share: float
    at_home_flag: float
    abstract_share_flag: float
    score_threshold: float


@dataclass(frozen=True)
class DownloadAudit:
    """The download cells against their regular cells: one row each, their years and types."""

    downloads: pl.DataFrame
    years: pl.DataFrame
    types: pl.DataFrame


def compute_journal_cells(regular_works: pl.DataFrame, works: pl.DataFrame) -> pl.DataFrame:
    """Each journal's presence: one row per journal, field and decade it has a kept regular work.

    ``regular_works`` holds the kept regular works (``work_id``, ``decade``, ``fields``);
    ``works`` the metadata (``work_id``, ``journal``).
    """
    return (
        _with_journal(regular_works, works)
        .explode("fields")
        .select("journal", pl.col("fields").alias("field"), "decade")
        .unique()
        .sort("journal", "field", "decade")
    )


def compute_home_fields(
    regular_works: pl.DataFrame, works: pl.DataFrame, *, home_share: float
) -> pl.DataFrame:
    """Each journal's home fields (``journal``, ``field``), from its kept regular works.

    A field is a home field when at least ``home_share`` of the journal's kept regular works list
    it, over every decade.
    """
    with_journal = _with_journal(regular_works, works)
    totals = with_journal.group_by("journal").agg(pl.len().alias("works"))
    return (
        with_journal.explode("fields")
        .group_by("journal", pl.col("fields").alias("field"))
        .agg(pl.len().alias("listing"))
        .join(totals, on="journal")
        .filter(pl.col("listing") >= home_share * pl.col("works"))
        .select("journal", "field")
        .sort("journal", "field")
    )


def build_audit_usages(
    pool_usages: pl.DataFrame, works: pl.DataFrame, home_fields: pl.DataFrame
) -> pl.DataFrame:
    """The pooled usages with their works' metadata and their journals' home fields.

    ``pool_usages`` are ``usages.usage_pools.find_part_pool_usages``'s rows over every part; the
    OCR-heavy usages are left out, as the pool leaves them out. ``works`` is
    ``corpus.work_metadata.build_audit_works``'s table. A journal with no home field (one absent
    from the regular samples) gets an empty list, so its usages are never at home.
    """
    homes = home_fields.group_by("journal").agg(pl.col("field").alias("home_fields"))
    return (
        pool_usages.filter(~pl.col("ocr_heavy"))
        .join(works, on="work_id", how="left")
        .join(homes, on="journal", how="left")
        .with_columns(pl.col("home_fields").fill_null(pl.lit([], dtype=pl.List(pl.String()))))
    )


def compute_divergence_bits(first: Mapping[str, int], second: Mapping[str, int]) -> float:
    """The Jensen-Shannon divergence in bits between two mixes of counts by category.

    The divergence, not scipy's distance (its square root): 0 for identical mixes, 1 for mixes
    with no category in common (Lin 1991).

    Raises:
        ValueError: if a mix is empty.
    """
    if not first or not second:
        raise ValueError("a mix with no counts has no divergence")
    categories = sorted(set(first) | set(second))
    first_counts = np.array([first.get(category, 0) for category in categories], dtype=float)
    second_counts = np.array([second.get(category, 0) for category in categories], dtype=float)
    return float(jensenshannon(first_counts, second_counts, base=2) ** 2)


def build_comparison_tables(
    comparisons: Sequence[Comparison],
    usages: pl.DataFrame,
    journal_cells: pl.DataFrame,
    coverage: pl.DataFrame,
    *,
    fields: Sequence[str],
    thresholds: AuditThresholds,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The periods table and the comparisons table, in the comparisons' order.

    ``usages`` is ``build_audit_usages``'s table, ``journal_cells`` ``compute_journal_cells``'s,
    ``coverage`` the coverage counts (empty when none were fetched, leaving the abstract shares
    null). ``fields`` are the corpus's, for the comparisons over all of them.
    """
    period_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    for comparison in comparisons:
        early, late = (
            _select_period_usages(usages, comparison, period) for _, period in comparison.periods
        )
        shared = set(_find_present_journals(journal_cells, comparison, comparison.early)) & set(
            _find_present_journals(journal_cells, comparison, comparison.late)
        )
        rows = [
            _measure_period(
                period_usages,
                comparison,
                name,
                period,
                shared_journals=shared,
                abstract_share=_compute_abstract_share(coverage, comparison.cells(period, fields)),
                score_threshold=thresholds.score_threshold,
            )
            for period_usages, (name, period) in zip((early, late), comparison.periods, strict=True)
        ]
        period_rows += rows
        comparison_rows.append(_measure_comparison(comparison, early, late, rows, thresholds))
    return (
        pl.DataFrame(period_rows, schema=AUDIT_PERIODS_COLUMNS),
        pl.DataFrame(comparison_rows, schema=AUDIT_COMPARISONS_COLUMNS),
    )


def summarize_audit(
    comparisons: pl.DataFrame, downloads: pl.DataFrame, *, thresholds: AuditThresholds
) -> dict[str, Any]:
    """The audit's counts and the verdict on Track B's sample, comparisons by id only.

    Track B re-cuts the current corpus when at least ``development_to_keep`` development
    comparisons and at least ``held_out_to_keep`` measurable held-out changes keep their sample;
    otherwise it gets a new sample. Held-out stable words are counted, outside the bar.
    """
    held_out = pl.col("purpose").str.starts_with("held_out")
    development = _count_kept(comparisons.filter(~held_out))
    changes = _count_kept(comparisons.filter(pl.col("purpose") == "held_out_change"))
    stable = _count_kept(comparisons.filter(pl.col("purpose") == "held_out_stable"))
    is_recut = (
        development["kept"] >= thresholds.development_to_keep
        and changes["kept"] >= thresholds.held_out_to_keep
    )
    return {
        "development_minimum": thresholds.development_minimum,
        "held_out_minimum": thresholds.held_out_minimum,
        "development_to_keep": thresholds.development_to_keep,
        "held_out_to_keep": thresholds.held_out_to_keep,
        "verdict": RECUT if is_recut else NEW_SAMPLE,
        "development": development,
        "held_out_change": changes,
        "held_out_stable": stable,
        "flagged_at_home": sorted(comparisons.filter("is_flagged_at_home")["comparison"]),
        "flagged_abstract_share": sorted(
            comparisons.filter("is_flagged_abstract_share")["comparison"]
        ),
        "download_cells": downloads.height,
        "download_cells_flagged": int(downloads["is_flagged"].sum()),
    }


def build_download_audit(
    download_works: pl.DataFrame,
    regular_works: pl.DataFrame,
    works: pl.DataFrame,
    home_fields: pl.DataFrame,
) -> DownloadAudit:
    """Each download cell against the regular cell of its field and decade (item 4).

    ``download_works`` holds the downloads' kept works (``token``, ``field``, ``decade``,
    ``work_id``, ``year``), a work once for each field it was downloaded for; ``regular_works`` the
    kept regular works (``work_id``, ``year``, ``decade``, ``fields``). Works are counted, not
    usages. The
    reference divergence is the regular cell's first five years against its last five; a download
    is flagged when it diverges from its regular cell by more than that.
    """
    homes = home_fields.group_by("journal").agg(pl.col("field").alias("home_fields"))
    described = works.join(homes, on="journal", how="left")
    regular_cells = regular_works.explode("fields").rename({"fields": "field"})
    rows, years, types = [], [], []
    cells = download_works.select("token", "field", "decade").unique().sort(pl.all())
    for token, field, decade in cells.iter_rows():
        download = download_works.filter(
            (pl.col("token") == token) & (pl.col("field") == field) & (pl.col("decade") == decade)
        ).join(described, on="work_id", how="left")
        regular = regular_cells.filter(
            (pl.col("field") == field) & (pl.col("decade") == decade)
        ).join(described, on="work_id", how="left")
        key = {"token": token, "field": field, "decade": decade}
        rows.append(key | _measure_download(download, regular, field, decade))
        years += [key | row for row in _count_side_by_side(download, regular, "year")]
        types += [
            key | {"document_type": row.pop("openalex_type")} | row
            for row in _count_side_by_side(download, regular, "openalex_type")
        ]
    return DownloadAudit(
        downloads=pl.DataFrame(rows, schema=AUDIT_DOWNLOADS_COLUMNS),
        years=pl.DataFrame(years, schema=AUDIT_DOWNLOAD_YEARS_COLUMNS),
        types=pl.DataFrame(types, schema=AUDIT_DOWNLOAD_TYPES_COLUMNS),
    )


def render_audit_page(
    periods: pl.DataFrame,
    comparisons: pl.DataFrame,
    downloads: pl.DataFrame,
    coverage: pl.DataFrame,
    summary: Mapping[str, Any],
) -> str:
    """The audit as a page: the verdict, each comparison, its periods, the downloads, coverage.

    No journal or publisher is named, and comparisons appear by id and downloads by token.
    """
    development, changes = summary["development"], summary["held_out_change"]
    verdict = (
        "Track B re-cuts the current corpus."
        if summary["verdict"] == RECUT
        else "Track B gets a new sample."
    )
    lines = [
        "# The corpus audit",
        "",
        "Inference step I1, pre-registered in `docs/corpus_audit.md`. A period's pool holds the "
        "usages the comparison draws from; the re-cut pool keeps those from journals present in "
        "the regular samples of both periods. Divergences are Jensen-Shannon divergences in "
        "bits; shares are percentages.",
        "",
        f"**{verdict}** {development['kept']} of {development['comparisons']} development "
        f"comparisons keep at least {summary['development_minimum']:,} re-cut usages in both "
        f"periods (the bar: {summary['development_to_keep']}); {changes['kept']} of "
        f"{changes['measurable']} measurable held-out changes keep at least "
        f"{summary['held_out_minimum']} (the bar: {summary['held_out_to_keep']}). Held-out "
        f"stable words: {summary['held_out_stable']['kept']} of "
        f"{summary['held_out_stable']['measurable']} measurable keep theirs, outside the bar.",
        "",
        "## The comparisons",
        "",
        "| Comparison | Purpose | Pool | Re-cut pool | Journal divergence | Publisher divergence "
        "| At home, change | Abstracts, change | Keeps its sample |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in comparisons.iter_rows(named=True):
        keeps = "yes" if row["keeps_sample"] else "**no**"
        if not row["is_measurable"]:
            keeps = "not measurable"
        at_home = _format_change(row["at_home_difference"], flagged=row["is_flagged_at_home"])
        abstracts = _format_change(
            row["abstract_share_difference"], flagged=row["is_flagged_abstract_share"]
        )
        lines.append(
            f"| {row['comparison']} | {row['purpose'].replace('_', ' ')} | "
            f"{row['early_pool']:,} / {row['late_pool']:,} | "
            f"{row['early_recut_pool']:,} / {row['late_recut_pool']:,} | "
            f"{_format_number(row['journal_divergence_bits'])} | "
            f"{_format_number(row['publisher_divergence_bits'])} | "
            f"{at_home} | {abstracts} | {keeps} |"
        )
    lines += [
        "",
        "## The periods",
        "",
        "| Comparison | Period | Decades | Pool | Journals | No journal | Five largest | Re-cut "
        "pool | At home | Publishers | Open access | Median score | Score under threshold | "
        "Abstracts |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in periods.iter_rows(named=True):
        lines.append(
            f"| {row['comparison']} | {row['period']} | {row['decades']} | {row['pool']:,} | "
            f"{row['journals']:,} | {_format_share(row['no_journal_share'])} | "
            f"{_format_share(row['top_five_share'])} | {row['recut_pool']:,} | "
            f"{_format_share(row['at_home_share'])} | {row['publishers']:,} | "
            f"{_format_share(row['open_access_share'])} | "
            f"{_format_number(row['median_topic_score'])} | "
            f"{_format_share(row['low_score_share'])} | {_format_share(row['abstract_share'])} |"
        )
    lines += _render_downloads(downloads) + _render_coverage(coverage)
    return "\n".join(lines) + "\n"


def _with_journal(regular_works: pl.DataFrame, works: pl.DataFrame) -> pl.DataFrame:
    """The kept regular works, each once, with their journal; works with none left out."""
    return (
        regular_works.unique("work_id", keep="first", maintain_order=True)
        .join(works.select("work_id", "journal"), on="work_id", how="inner")
        .filter(pl.col("journal").is_not_null())
    )


def _select_period_usages(
    usages: pl.DataFrame, comparison: Comparison, period: Period
) -> pl.DataFrame:
    """A comparison period's pooled usages: its target's, in its decades, in its field."""
    in_period = usages.filter(
        (pl.col("word") == comparison.target) & pl.col("decade").is_in(period.decades)
    )
    if comparison.field == ALL_FIELDS:
        return in_period
    return in_period.filter(pl.col("fields").list.contains(comparison.field))


def _find_present_journals(
    journal_cells: pl.DataFrame, comparison: Comparison, period: Period
) -> list[str]:
    """The journals with a kept regular work in the period's cells (every field's, over all)."""
    in_period = journal_cells.filter(pl.col("decade").is_in(period.decades))
    if comparison.field != ALL_FIELDS:
        in_period = in_period.filter(pl.col("field") == comparison.field)
    return in_period["journal"].unique().to_list()


def _is_at_home(comparison: Comparison) -> pl.Expr:
    """Whether a usage's journal has the cell's field among its home fields."""
    if comparison.field == ALL_FIELDS:
        return pl.col("fields").list.set_intersection(pl.col("home_fields")).list.len() > 0
    return pl.col("home_fields").list.contains(comparison.field)


def _measure_period(
    usages: pl.DataFrame,
    comparison: Comparison,
    name: str,
    period: Period,
    *,
    shared_journals: set[str],
    abstract_share: float | None,
    score_threshold: float,
) -> dict[str, Any]:
    """One row of the periods table."""
    journals = _count_mix(usages, "journal")
    with_journal = usages.filter(pl.col("journal").is_not_null())
    largest = sorted(journals.values(), reverse=True)[:TOP_JOURNALS]
    open_access = usages["is_open_access"].drop_nulls()
    scores = usages["topic_score"].drop_nulls()
    return {
        "comparison": comparison.comparison,
        "purpose": comparison.purpose,
        "field": comparison.field,
        "period": name,
        "decades": str(period),
        "pool": usages.height,
        "journals": len(journals),
        "no_journal_share": _share(usages.height - with_journal.height, usages.height),
        "top_five_share": _share(sum(largest), usages.height),
        "recut_pool": usages.filter(pl.col("journal").is_in(sorted(shared_journals))).height,
        "at_home_share": _share(
            int(with_journal.select(_is_at_home(comparison).sum()).item()), with_journal.height
        ),
        "publishers": len(_count_mix(usages, "publisher")),
        "open_access_share": _share(int(open_access.sum()), open_access.len()),
        "median_topic_score": scores.median() if scores.len() else None,
        "low_score_share": _share(int((scores < score_threshold).sum()), scores.len()),
        "abstract_share": abstract_share,
    }


def _measure_comparison(
    comparison: Comparison,
    early: pl.DataFrame,
    late: pl.DataFrame,
    periods: Sequence[Mapping[str, Any]],
    thresholds: AuditThresholds,
) -> dict[str, Any]:
    """One row of the comparisons table, from its two periods' usages and rows."""
    first, second = periods
    minimum = (
        thresholds.held_out_minimum if comparison.is_held_out else thresholds.development_minimum
    )
    # A development comparison is always measured; a held-out one only above the floor
    is_measurable = not comparison.is_held_out or (
        min(first["pool"], second["pool"]) >= thresholds.held_out_minimum
    )
    at_home = _difference(first["at_home_share"], second["at_home_share"])
    abstracts = _difference(first["abstract_share"], second["abstract_share"])
    return {
        "comparison": comparison.comparison,
        "purpose": comparison.purpose,
        "field": comparison.field,
        "early_pool": first["pool"],
        "late_pool": second["pool"],
        "early_recut_pool": first["recut_pool"],
        "late_recut_pool": second["recut_pool"],
        "journal_divergence_bits": _compute_mix_divergence(early, late, "journal"),
        "publisher_divergence_bits": _compute_mix_divergence(early, late, "publisher"),
        "at_home_difference": at_home,
        "abstract_share_difference": abstracts,
        "is_measurable": is_measurable,
        "keeps_sample": is_measurable and min(first["recut_pool"], second["recut_pool"]) >= minimum,
        "is_flagged_at_home": at_home is not None and abs(at_home) > thresholds.at_home_flag,
        "is_flagged_abstract_share": abstracts is not None
        and abs(abstracts) > thresholds.abstract_share_flag,
    }


def _measure_download(
    download: pl.DataFrame, regular: pl.DataFrame, field: str, decade: int
) -> dict[str, Any]:
    """A download cell's row, less its key: sizes, shared works, divergences, shares at home."""
    first_half = regular.filter(pl.col("year") < decade + _HALF_DECADE)
    second_half = regular.filter(pl.col("year") >= decade + _HALF_DECADE)
    divergence = _compute_mix_divergence(download, regular, "journal")
    reference = _compute_mix_divergence(first_half, second_half, "journal")
    return {
        "download_works": download.height,
        "regular_works": regular.height,
        "shared_works": download.join(regular, on="work_id", how="semi").height,
        "journal_divergence_bits": divergence,
        "reference_divergence_bits": reference,
        "download_at_home_share": _compute_works_at_home(download, field),
        "regular_at_home_share": _compute_works_at_home(regular, field),
        "is_flagged": divergence is not None and reference is not None and divergence > reference,
    }


def _compute_works_at_home(works: pl.DataFrame, field: str) -> float | None:
    """The share of works with a journal whose journal has ``field`` among its home fields."""
    with_journal = works.filter(pl.col("journal").is_not_null())
    at_home = with_journal.select(pl.col("home_fields").list.contains(field).fill_null(value=False))
    return _share(int(at_home.to_series().sum()), with_journal.height)


def _count_side_by_side(
    download: pl.DataFrame, regular: pl.DataFrame, column: str
) -> list[dict[str, Any]]:
    """The download's and the regular cell's works per value of ``column``, nulls left out."""
    counts = (
        pl.concat(
            [
                download.select(column).with_columns(pl.lit("download_works").alias("side")),
                regular.select(column).with_columns(pl.lit("regular_works").alias("side")),
            ]
        )
        .drop_nulls(column)
        .group_by(column, "side")
        .agg(pl.len().cast(pl.Int64).alias("works"))
    )
    rows = []
    for value in sorted(set(counts[column])):
        by_side = dict(counts.filter(pl.col(column) == value).select("side", "works").iter_rows())
        rows.append(
            {
                column: value,
                "download_works": by_side.get("download_works", 0),
                "regular_works": by_side.get("regular_works", 0),
            }
        )
    return rows


def _compute_mix_divergence(first: pl.DataFrame, second: pl.DataFrame, column: str) -> float | None:
    """The divergence between two tables' mixes of ``column``; none when either mix is empty."""
    first_mix, second_mix = _count_mix(first, column), _count_mix(second, column)
    if not first_mix or not second_mix:
        return None
    return compute_divergence_bits(first_mix, second_mix)


def _count_mix(table: pl.DataFrame, column: str) -> dict[str, int]:
    """The rows per value of ``column``, nulls left out."""
    counts = table.drop_nulls(column).group_by(column).agg(pl.len())
    return {str(value): int(count) for value, count in counts.iter_rows()}


def _compute_abstract_share(
    coverage: pl.DataFrame, cells: Sequence[tuple[str, int]]
) -> float | None:
    """OpenAlex's share of works with an abstract over the cells; none unless every cell has it."""
    in_cells = coverage.filter(pl.col("group") == "all").join(
        pl.DataFrame(cells, schema={"field": pl.String(), "decade": pl.Int64()}, orient="row"),
        on=["field", "decade"],
        how="semi",
    )
    totals = dict(in_cells.group_by("measure").agg(pl.col("count").sum()).iter_rows())
    counted_cells = in_cells.filter(pl.col("measure") == "works").select("field", "decade")
    if counted_cells.unique().height < len(set(cells)) or "with_abstract" not in totals:
        return None
    return _share(int(totals["with_abstract"]), int(totals["works"]))


def _count_kept(comparisons: pl.DataFrame) -> dict[str, Any]:
    """The comparisons, the measurable ones and those keeping their sample, with their ids."""
    kept = comparisons.filter("keeps_sample")
    return {
        "comparisons": comparisons.height,
        "measurable": int(comparisons["is_measurable"].sum()),
        "kept": kept.height,
        "kept_comparisons": sorted(kept["comparison"]),
    }


def _share(part: int, whole: int) -> float | None:
    """``part`` over ``whole``; none when ``whole`` is 0."""
    return part / whole if whole else None


def _difference(early: float | None, late: float | None) -> float | None:
    """The late share less the early one; none when either is missing."""
    if early is None or late is None:
        return None
    return late - early


def _render_downloads(downloads: pl.DataFrame) -> list[str]:
    if downloads.is_empty():
        return []
    lines = [
        "",
        "## The downloads against their regular cells",
        "",
        "Works, not usages. A download is flagged when its journal mix diverges from its regular "
        "cell's by more than the regular cell's first five years diverge from its last five.",
        "",
        "| Download | Field | Decade | Works | Regular works | Shared | Journal divergence | "
        "Halves' divergence | At home | Regular at home |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in downloads.iter_rows(named=True):
        divergence = _format_number(row["journal_divergence_bits"])
        lines.append(
            f"| {row['token']} | {row['field']} | {row['decade']} | {row['download_works']:,} | "
            f"{row['regular_works']:,} | {row['shared_works']:,} | "
            f"{f'**{divergence}**' if row['is_flagged'] else divergence} | "
            f"{_format_number(row['reference_divergence_bits'])} | "
            f"{_format_share(row['download_at_home_share'])} | "
            f"{_format_share(row['regular_at_home_share'])} |"
        )
    return lines


def _render_coverage(coverage: pl.DataFrame) -> list[str]:
    if coverage.is_empty():
        return ["", "## Coverage", "", "No coverage counts were fetched."]
    totals = (
        coverage.filter(pl.col("group") == "all")
        .pivot(on="measure", index=["field", "decade"], values="count")
        .sort("field", "decade")
    )
    fetched = str(coverage["fetched"].max())
    lines = [
        "",
        "## Coverage",
        "",
        f"OpenAlex's counts under the corpus's filters, fetched {fetched}.",
        "",
        "| Field | Decade | Works | With an abstract | Share |",
        "|---|---|---|---|---|",
    ]
    for row in totals.iter_rows(named=True):
        works, with_abstract = row.get("works"), row.get("with_abstract")
        share = None if works is None or with_abstract is None else _share(with_abstract, works)
        lines.append(
            f"| {row['field']} | {row['decade']} | {_format_count(works)} | "
            f"{_format_count(with_abstract)} | {_format_share(share)} |"
        )
    return lines


def _format_share(share: float | None) -> str:
    return "" if share is None else f"{100 * share:.1f}%"


def _format_number(value: float | None) -> str:
    return "" if value is None else f"{value:.3f}"


def _format_count(value: int | None) -> str:
    return "" if value is None else f"{value:,}"


def _format_change(change: float | None, *, flagged: bool) -> str:
    if change is None:
        return ""
    text = f"{100 * change:+.1f} points"
    return f"**{text}**" if flagged else text
