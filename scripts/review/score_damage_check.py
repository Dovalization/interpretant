"""Read the OCR check's revision once on the confirmation samples (`docs/junk_gate.md`).

The revision's test. The damage detector's scores (`usage_damage_scores`, written by the
`score_usage_damage` stage) are set against the judges' damage marks on the confirmation samples'
usages, which no script read before this one; usages of works that are in L or E are left out.

- **The bars:** an area under the ROC curve (AUC) of at least 0.75, and of at least 0.70 inside
  decades (each decade's area, averaged by its damaged count).
- **Reported with no bar:** at the cut set on L (a usage is OCR-heavy at or above it), the
  sensitivity, the specificity and the damaged share of the flagged; the share flagged in each
  decade; and the first OCR score's AUC on the same usages that have one.

It runs once: it refuses when its result exists, when the checkout does not keep the revision
(`pipelines.preregistration.check_scoring`: the revision's commit, this script, the codebook and
the confirmation draw's key and counts as committed), and until the author's check of the marks is
scored (`scripts/review/damage_check.py`); under that check's bar it needs `--decided`, given once
the author's decision is written in the plan.

Prints and writes rates only. Run on the runner from the repository root:
`python scripts/review/score_damage_check.py --revision COMMIT`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import polars as pl
from sklearn.metrics import roc_auc_score

from interpretant.catalog.config import CatalogConfig, read_catalog
from interpretant.catalog.junk_gate import JunkLabels, load_junk_labels
from interpretant.catalog.usage_damage import USAGE_KEY, load_usage_damage_scores
from interpretant.catalog.words import load_words
from interpretant.pipelines.preregistration import OCR_CHECK, PreregistrationError, check_scoring
from interpretant.review.ocr_damage import (
    AUC_BAR,
    INSIDE_DECADES_AUC_BAR,
    compute_auc_inside_groups,
)

GATE_FOLDER = Path("data/review/junk_gate")
CONFIRMATION_FOLDER = GATE_FOLDER / "confirmation"
RESULT = GATE_FOLDER / "ocr_check.json"
AUTHOR_CHECK = GATE_FOLDER / "damage_check.json"
TRAINING_SETS = ("labelled", "enrichment")


def check_preregistration(root: Path, revision: str, *, decided: bool) -> None:
    """Refuse to read the test from a checkout that does not keep the revision, or too early.

    Raises:
        SystemExit: naming the first rule that is broken.
    """
    if (root / RESULT).exists():
        raise SystemExit(f"not read: {RESULT} exists: the test is read once")
    try:
        check_scoring(OCR_CHECK, root, CONFIRMATION_FOLDER, revision, None)
    except PreregistrationError as exc:
        raise SystemExit(f"not read: {exc}") from exc
    author_check = root / AUTHOR_CHECK
    author = json.loads(author_check.read_text()).get("author") if author_check.exists() else None
    if author is None:
        raise SystemExit("not read: the author's check of the damage marks is not scored yet")
    if not author["meets_bar"] and not decided:
        raise SystemExit(
            f"not read: the author agrees on {author['agree']} of {author['items']} marks, under "
            f"the bar of {author['bar']}: the author decides first (then pass --decided)"
        )


def find_test_usages(labels: JunkLabels, lemmas: dict[str, str]) -> pl.DataFrame:
    """The confirmation samples' usages by their key, decade and damage mark.

    A usage of a work that is in L or E is left out. ``lemmas`` maps a word's reported name to
    the name the usages table gives it.
    """
    seen = {label.work_id for label in labels.items.values() if label.set in TRAINING_SETS}
    rows = [
        (label.work_id, lemmas[label.word], label.content_key, label.decade, label.damaged == "yes")
        for label in labels.items.values()
        if label.set == "confirmation" and label.work_id not in seen
    ]
    return pl.DataFrame(
        rows,
        schema={
            "work_id": pl.String(),
            "word": pl.String(),
            "content_key": pl.String(),
            "decade": pl.Int64(),
            "is_damaged": pl.Boolean(),
        },
        orient="row",
    )


def score_check(usages: pl.DataFrame) -> dict[str, Any]:
    """The detector on the test's usages: its areas against the bars, and what the cut flags.

    ``usages`` holds each usage's decade, damage mark, damage probability, OCR-heavy flag and
    first OCR score (null when the sentence had none).

    Raises:
        SystemExit: if the usages are all damaged or none is.
    """
    damaged = usages["is_damaged"].to_numpy()
    if damaged.all() or not damaged.any():
        raise SystemExit("the test needs both damaged and undamaged usages")
    probability = usages["damage_probability"].to_numpy()
    flagged = usages["ocr_heavy"].to_numpy()
    auc = float(roc_auc_score(damaged, probability))
    inside = compute_auc_inside_groups(probability, damaged, usages["decade"].to_numpy())
    with_first = usages.drop_nulls("first_score")
    by_decade = (
        usages.group_by("decade")
        .agg(
            pl.len().alias("usages"),
            pl.col("is_damaged").sum().alias("damaged"),
            pl.col("ocr_heavy").mean().alias("flagged_share"),
        )
        .sort("decade")
    )
    return {
        "usages": int(damaged.size),
        "damaged": int(damaged.sum()),
        "auc": round(auc, 4),
        "auc_bar": AUC_BAR,
        "auc_inside_decades": round(inside, 4),
        "auc_inside_decades_bar": INSIDE_DECADES_AUC_BAR,
        "passes": auc >= AUC_BAR and inside >= INSIDE_DECADES_AUC_BAR,
        "at_the_cut": {
            "flagged": int(flagged.sum()),
            "flagged_share": round(float(flagged.mean()), 4),
            "sensitivity": round(float(flagged[damaged].mean()), 4),
            "specificity": round(float((~flagged[~damaged]).mean()), 4),
            "damaged_share_of_flagged": round(float(damaged[flagged].mean()), 4)
            if flagged.any()
            else None,
        },
        "by_decade": {
            str(decade): {"usages": count, "damaged": marked, "flagged_share": round(share, 4)}
            for decade, count, marked, share in by_decade.iter_rows()
        },
        "first_score": {
            "usages_with_a_score": with_first.height,
            "auc": round(
                float(
                    roc_auc_score(
                        with_first["is_damaged"].to_numpy(), with_first["first_score"].to_numpy()
                    )
                ),
                4,
            ),
        },
    }


def load_test_usages(catalog: CatalogConfig) -> pl.DataFrame:
    """The test's usages with the detector's score and flag and the first OCR score.

    Raises:
        SystemExit: if a usage of the test has no damage score.
    """
    lemmas = {word.reported_name: word.lemma for word in load_words(catalog)}
    usages = find_test_usages(load_junk_labels(catalog), lemmas)
    first = pl.read_parquet(catalog.usage_ocr_scores.path).select(
        *USAGE_KEY, pl.col("ocr_unknown_share").alias("first_score")
    )
    scored = usages.join(load_usage_damage_scores(catalog), on=USAGE_KEY, how="left").join(
        first, on=USAGE_KEY, how="left"
    )
    missing = scored["damage_probability"].null_count()
    if missing:
        raise SystemExit(f"{missing} of the test's usages have no damage score")
    return scored


def main() -> None:
    """Check the pre-registration, read the test, and write and print its result."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--revision", required=True, help="the commit of the plan's revision")
    parser.add_argument(
        "--decided",
        action="store_true",
        help="the author's check fell under its bar and the author's decision is in the plan",
    )
    options = parser.parse_args()
    root = Path.cwd()
    check_preregistration(root, options.revision, decided=options.decided)
    catalog = read_catalog()
    metrics = json.loads(catalog.damage_detector_metrics.path.read_text())
    result = {
        "revision": options.revision,
        "model": metrics["model"],
        "cut": metrics["labelled"]["cut"],
    } | score_check(load_test_usages(catalog))
    (root / RESULT).write_text(json.dumps(result, indent=1) + "\n")
    cut = result["at_the_cut"]
    sys.stdout.write(
        f"AUC {result['auc']} (bar {AUC_BAR}), inside decades {result['auc_inside_decades']} "
        f"(bar {INSIDE_DECADES_AUC_BAR}): the test {'passes' if result['passes'] else 'fails'}\n"
        f"at the cut: {cut['flagged_share']:.1%} flagged, sensitivity {cut['sensitivity']}, "
        f"specificity {cut['specificity']}, {cut['damaged_share_of_flagged']} of the flagged "
        f"damaged; the first score's AUC {result['first_score']['auc']}\n"
    )


if __name__ == "__main__":
    main()
