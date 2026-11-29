"""The author's check of the judges' damage marks (`docs/junk_gate.md`, the OCR check's revision).

Draws 40 of L's usages from records the judges call the work's own prose, 5 in each decade: 3
marked damaged and 2 not in every other decade from the first, 2 and 3 in the rest, so 20 are
marked damaged and 20 are not. Each group takes the items with the smallest sha256 of
``seed:item id``, an item whose record is already drawn passed over, and the 40 are shuffled so
the page shows them blind. With the author's answers beside the draw, it is scored: the answers
that agree with the judges' marks, of all and of each group.

Run from the repository root: ``python scripts/review/damage_check.py`` writes
``data/review/junk_gate/damage_check.json`` (the seed and the drawn items), with the score when
``damage_check_author.json`` is there. The page is ``records_page.py`` with
``--template scripts/review/damage_template.html --key items``.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from interpretant.catalog.config import read_catalog
from interpretant.catalog.junk_gate import JunkLabel, JunkLabels, load_junk_labels

GATE_FOLDER = Path("data/review/junk_gate")
SEED = 20261411
PER_DECADE = 5
# The marked-damaged items of a decade: 3 in every other decade from the first, 2 in the rest
DAMAGED_PER_DECADE = (3, 2)
# Under this many agreeing answers of 40, the author decides before the detector is tested
AGREEMENT_BAR = 32
GROUPS = {True: "damaged", False: "clean"}
ANSWERS = ("damaged", "clean", "unsure")


def is_own_prose_usage(label: JunkLabel) -> bool:
    """Whether the item is one of L's and the judges call its record and sentence own prose."""
    return label.set == "labelled" and label.verdict != "junk" and label.sentence != "other"


def draw_damage_check(labels: JunkLabels, seed: int) -> list[dict[str, Any]]:
    """The check's items: each decade's marked-damaged and unmarked items, shuffled.

    Raises:
        SystemExit: if a decade has too few items of a group.
    """
    ordered = sorted(
        (item_id for item_id, label in labels.items.items() if is_own_prose_usage(label)),
        key=lambda item_id: hashlib.sha256(f"{seed}:{item_id}".encode()).hexdigest(),
    )
    decades = sorted({labels.items[item_id].decade for item_id in ordered})
    drawn: list[dict[str, Any]] = []
    work_ids: set[str] = set()
    for position, decade in enumerate(decades):
        damaged_count = DAMAGED_PER_DECADE[position % len(DAMAGED_PER_DECADE)]
        for is_damaged, size in ((True, damaged_count), (False, PER_DECADE - damaged_count)):
            picked: list[str] = []
            for item_id in ordered:
                label = labels.items[item_id]
                if len(picked) == size:
                    break
                if label.decade != decade or (label.damaged == "yes") != is_damaged:
                    continue
                if label.work_id not in work_ids:
                    picked.append(item_id)
                    work_ids.add(label.work_id)
            if len(picked) < size:
                raise SystemExit(
                    f"the {decade}s have {len(picked)} {GROUPS[is_damaged]} items, not {size}"
                )
            drawn += [
                {"id": item_id, "decade": decade, "group": GROUPS[is_damaged]} for item_id in picked
            ]
    random.Random(seed).shuffle(drawn)
    return drawn


def score_damage_check(
    drawn: Sequence[Mapping[str, Any]], author: Mapping[str, str]
) -> dict[str, Any]:
    """The author's answers against the judges' damage marks, of all and of each group.

    An ``unsure`` answer agrees with neither mark.

    Raises:
        SystemExit: if the answers are not on exactly the drawn items, or one is not an answer.
    """
    if set(author) != {entry["id"] for entry in drawn}:
        raise SystemExit("the author's answers are not on the drawn items")
    unknown = sorted(set(author.values()) - set(ANSWERS))
    if unknown:
        raise SystemExit(f"answers that are not {ANSWERS}: {unknown}")
    agreeing = [entry["id"] for entry in drawn if author[entry["id"]] == entry["group"]]
    groups = {
        group: {
            "items": sum(entry["group"] == group for entry in drawn),
            "agree": sum(entry["group"] == group and entry["id"] in agreeing for entry in drawn),
        }
        for group in GROUPS.values()
    }
    return {
        "items": len(drawn),
        "agree": len(agreeing),
        "unsure": sum(answer == "unsure" for answer in author.values()),
        "groups": groups,
        "bar": AGREEMENT_BAR,
        "meets_bar": len(agreeing) >= AGREEMENT_BAR,
        "disagreements": sorted({entry["id"] for entry in drawn} - set(agreeing)),
    }


def load_author_answers(path: Path) -> dict[str, str]:
    """The author's answers by item id: each an answer, or the review page's object holding one."""
    if not path.exists():
        return {}
    answers: dict[str, Any] = json.loads(path.read_text())
    return {
        item_id: answer["verdict"] if isinstance(answer, dict) else answer
        for item_id, answer in answers.items()
    }


def main() -> None:
    """Draw the check, score it when the author's answers are there, and write both."""
    drawn = draw_damage_check(load_junk_labels(read_catalog()), SEED)
    results: dict[str, Any] = {"seed": SEED, "items": drawn}
    summary = f"{len(drawn)} items drawn with seed {SEED}"
    author = load_author_answers(GATE_FOLDER / "damage_check_author.json")
    if author:
        results["author"] = score_damage_check(drawn, author)
        summary += f"; the author agrees on {results['author']['agree']}"
    path = GATE_FOLDER / "damage_check.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=1) + "\n")
    sys.stdout.write(summary + "\n")


if __name__ == "__main__":
    main()
