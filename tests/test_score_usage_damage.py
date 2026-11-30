"""The score-usage-damage stage on synthetic records, with a stand-in Ollama server.

Records 1 to 60 in the 1990s and 61 to 120 in the 2000s; every sixth is junk, whose middle
sentence is damaged, and every fifth also holds the held-out word in the same sentence. L labels
the *attention* usage of records 1 to 100 and the held-out usage of record 5, the judges marking
the damaged sentences. The stand-in answers a damaged sentence 0.9 and a clean one 0.1, so the cut
falls on the damaged sentences.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest

from interpretant.catalog.config import CatalogConfig, read_catalog
from interpretant.catalog.junk_gate import JunkLabels, save_junk_labels
from interpretant.catalog.usage_damage import (
    USAGE_DAMAGE_SCORES_COLUMNS,
    USAGE_KEY,
    load_damage_decisions,
    load_usage_damage_scores,
    read_damage_manifest,
)
from interpretant.pipelines.judge_ollama import OllamaRequestError
from interpretant.pipelines.params import DamageSettings
from interpretant.pipelines.score_usage_damage import (
    DamageScoringIncompleteError,
    score_usage_damage,
)
from interpretant.review.junk_gate import OPEN_MARK
from tests.junk_gate_records import (
    JUNK,
    PROSE,
    SEALED,
    SyntheticRecord,
    build_label,
    write_download,
    write_records,
    write_words,
)

REPOSITORY = Path(__file__).resolve().parents[1]
SETTINGS = DamageSettings(
    codebook=REPOSITORY / "curated" / "judging" / "junk_gate" / "prompt.md",
    model="damage-model",
    damaged_share=0.5,
    keep_alive="1m",
    chunk_size=7,
)
NUMBERS = range(1, 121)
DAMAGED = {number for number in NUMBERS if number % 6 == 0}
WITH_NETWORK = {number for number in NUMBERS if number % 5 == 0}
USAGES = len(NUMBERS) + len(WITH_NETWORK)


class StandInServer:
    """Answers the damage question: 0.9 for the damaged sentence, 0.1 otherwise.

    The requests whose positions are in ``failing`` (counting decision requests from 0) fail.
    """

    def __init__(self, failing: frozenset[int] = frozenset()) -> None:
        self.failing = failing
        self.decisions: list[dict[str, Any]] = []
        self.unloaded: list[str] = []

    def __call__(self, path: str, body: dict[str, Any] | None) -> dict[str, Any]:
        assert body is not None
        if path == "/api/generate":
            self.unloaded.append(body["model"])
            return {}
        position = len(self.decisions)
        self.decisions.append(body)
        if position in self.failing:
            raise OllamaRequestError("the server refused")
        damaged = 0.9 if "qnick" in body["state"] else 0.1
        return {"answers": {"damaged": {"type": "noul", "noul": damaged}}}


@pytest.fixture
def corpus(tmp_path: Path) -> SimpleNamespace:
    shutil.copy(REPOSITORY / "catalog.yaml", tmp_path / "catalog.yaml")
    catalog = read_catalog(tmp_path / "catalog.yaml")
    write_words(catalog)
    records = [
        SyntheticRecord(
            number,
            1995 if number <= 60 else 2005,
            is_junk=number in DAMAGED,
            has_network=number in WITH_NETWORK,
        )
        for number in NUMBERS
    ]
    usages = write_records(catalog, records)
    labelled = [(number, "attention") for number in range(1, 101)] + [(5, "network")]
    labels = [
        build_label(
            usages[number, word],
            "labelled",
            decade=1990 if number <= 60 else 2000,
            verdict="abstract",
            damaged="yes" if number in DAMAGED else "no",
        )
        for number, word in labelled
    ]
    # A confirmation item marked against the model: the stage must never read it
    unread = build_label(
        usages[110, "attention"], "confirmation", decade=2000, verdict="abstract", damaged="yes"
    )
    items = {f"S{index:04d}": label for index, label in enumerate(labels, start=1)}
    save_junk_labels(catalog, JunkLabels(codebook_sha256="c" * 64, items=items | {"C0001": unread}))
    return SimpleNamespace(catalog=catalog, root=tmp_path / "decisions")


def run(corpus: SimpleNamespace, server: StandInServer, **options: Any) -> Any:
    return score_usage_damage(corpus.catalog, SETTINGS, server, root=corpus.root, **options)


def test_every_drawn_usage_is_asked_about_its_own_sentence_once(corpus: SimpleNamespace) -> None:
    server = StandInServer()

    result = run(corpus, server)

    decisions = load_damage_decisions(corpus.root)
    assert result.needed == result.scored == decisions.height == USAGES == len(server.decisions)
    assert decisions.select(USAGE_KEY).is_unique().all()
    assert set(decisions["word"]) == {"attention", "network"}
    assert {body["state"] for body in server.decisions} == {PROSE[1], JUNK[1]}
    assert all(OPEN_MARK not in body["state"] for body in server.decisions)
    assert all(list(body["questions"]) == ["damaged"] for body in server.decisions)
    assert {body["model"] for body in server.decisions} == {"damage-model"}
    assert server.unloaded == ["damage-model"]


def test_the_cut_is_set_on_l_and_every_usage_at_or_above_it_is_ocr_heavy(
    corpus: SimpleNamespace,
) -> None:
    result = run(corpus, StandInServer())

    scores = load_usage_damage_scores(corpus.catalog)
    assert scores.schema == USAGE_DAMAGE_SCORES_COLUMNS
    assert scores.height == USAGES
    damaged_usages = len(DAMAGED) + len(DAMAGED & WITH_NETWORK)
    assert result.ocr_heavy == int(scores["ocr_heavy"].sum()) == damaged_usages
    assert scores.filter("ocr_heavy")["damage_probability"].unique().to_list() == [0.9]
    assert result.check is not None
    assert result.check.cut == pytest.approx(0.9)
    assert result.check.auc == result.check.auc_inside_groups == 1.0
    assert result.check.sentences == 101
    assert result.check.damaged == len([number for number in DAMAGED if number <= 100])
    assert result.check.found_share == result.check.damaged_share_of_flagged == 1.0


def test_the_metrics_report_l_and_the_flagged_usages_by_decade_with_no_word(
    corpus: SimpleNamespace,
) -> None:
    run(corpus, StandInServer())

    text = corpus.catalog.damage_detector_metrics.path.read_text()
    metrics = json.loads(text)
    assert metrics["model"] == "damage-model"
    assert metrics["usages"] == USAGES
    assert metrics["labelled"]["sentences"] == 101
    assert metrics["labelled"]["auc"] == metrics["labelled"]["auc_inside_decades"] == 1.0
    assert metrics["labelled"]["found_share"] == 1.0
    assert set(metrics["labelled"]["flagged_share_by_decade"]) == {"1990", "2000"}
    assert set(metrics["ocr_heavy"]["share_by_decade"]) == {"1990", "2000"}
    assert metrics["ocr_heavy"]["usages"] == len(DAMAGED) + len(DAMAGED & WITH_NETWORK)
    assert "attention" not in text and "network" not in text and SEALED not in text


def test_a_stopped_run_resumes_with_the_usages_it_lacks_and_writes_no_scores_before(
    corpus: SimpleNamespace,
) -> None:
    with pytest.raises(DamageScoringIncompleteError, match="1 usages failed"):
        run(corpus, StandInServer(failing=frozenset({2, 3})))
    assert load_damage_decisions(corpus.root).height == USAGES - 1
    assert not corpus.catalog.usage_damage_scores.path.exists()
    server = StandInServer()

    result = run(corpus, server)

    assert result.scored == 1 == len(server.decisions)
    assert load_damage_decisions(corpus.root).height == USAGES
    assert load_usage_damage_scores(corpus.catalog).height == USAGES


def test_a_finished_run_asks_nothing_again(corpus: SimpleNamespace) -> None:
    run(corpus, StandInServer())
    server = StandInServer()

    result = run(corpus, server)

    assert result.scored == 0
    assert server.decisions == [] and server.unloaded == []
    assert result.ocr_heavy == len(DAMAGED) + len(DAMAGED & WITH_NETWORK)


def test_decisions_made_with_another_model_are_refused_and_kept(corpus: SimpleNamespace) -> None:
    run(corpus, StandInServer())
    other = SETTINGS.model_copy(update={"model": "another-model"})

    with pytest.raises(ValueError, match="another model; move"):
        score_usage_damage(corpus.catalog, other, StandInServer(), root=corpus.root)
    assert read_damage_manifest(corpus.root)["model"] == "damage-model"
    assert load_damage_decisions(corpus.root).height == USAGES


def test_a_trial_scores_only_the_first_usages_and_sets_no_cut(corpus: SimpleNamespace) -> None:
    result = run(corpus, StandInServer(), limit=3)

    assert (result.needed, result.scored) == (3, 3)
    assert result.check is None and result.ocr_heavy is None
    assert load_damage_decisions(corpus.root).height == 3
    assert not corpus.catalog.usage_damage_scores.path.exists()
    assert not corpus.catalog.damage_detector_metrics.path.exists()


def test_a_labelled_usage_that_is_not_drawn_stops_the_stage(corpus: SimpleNamespace) -> None:
    catalog: CatalogConfig = corpus.catalog
    labels = json.loads(catalog.junk_labels.path.read_text())
    labels["items"]["S0001"]["content_key"] = "0" * 16
    catalog.junk_labels.path.write_text(json.dumps(labels))

    with pytest.raises(ValueError, match="1 of L's usages have no score"):
        run(corpus, StandInServer())


def test_a_usage_in_two_parts_is_scored_once(corpus: SimpleNamespace) -> None:
    catalog: CatalogConfig = corpus.catalog
    folder = catalog.usages.path
    first = sorted(folder.iterdir())[0]
    copy = pl.read_parquet(first).head(4)
    second = sorted(folder.iterdir())[1]
    pl.concat([pl.read_parquet(second), copy]).write_parquet(second)
    abstracts = catalog.abstracts.path
    first_abstracts, second_abstracts = sorted(abstracts.iterdir())[:2]
    moved = pl.read_parquet(first_abstracts).filter(
        pl.col("work_id").is_in(copy["work_id"].to_list())
    )
    pl.concat([pl.read_parquet(second_abstracts), moved]).write_parquet(second_abstracts)

    result = run(corpus, StandInServer())

    assert result.needed == USAGES


def test_a_downloads_own_usages_are_scored_and_counted_apart(corpus: SimpleNamespace) -> None:
    catalog: CatalogConfig = corpus.catalog
    run(corpus, StandInServer())
    regular_scores = load_usage_damage_scores(catalog)
    regular_metrics = json.loads(catalog.damage_detector_metrics.path.read_text())
    # The part sorts before every regular one, and record 61 is also a regular record
    download = [
        SyntheticRecord(61, 2005, is_junk=False, has_network=False),
        SyntheticRecord(501, 2005, is_junk=True, has_network=False),
        SyntheticRecord(502, 2005, is_junk=False, has_network=False),
    ]
    write_download(catalog, download, part="aa_2000.attention", scored=())
    server = StandInServer()

    result = run(corpus, server)

    scores = load_usage_damage_scores(catalog)
    metrics = json.loads(catalog.damage_detector_metrics.path.read_text())
    assert result.scored == 2 == len(server.decisions)
    assert scores.height == USAGES + 2
    assert scores.join(regular_scores, on=USAGE_KEY, how="semi").equals(regular_scores)
    assert {name: metrics[name] for name in regular_metrics} == regular_metrics
    assert metrics["downloads"] == {
        "usages": 2,
        "ocr_heavy": {"usages": 1, "share": 0.5, "share_by_decade": {"2000": 0.5}},
    }


def test_the_params_hold_the_revisions_model_and_cut() -> None:
    settings = DamageSettings()

    assert settings.model == "pplx-decider-flash:4b"
    assert settings.damaged_share == 0.5
    assert settings.codebook == Path("curated/judging/junk_gate/prompt.md")
