"""Which detector best separates the sentences the judges marked damaged (an experiment on L).

The pilot of the OCR check's revision (`docs/junk_gate.md`), leaving the stages alone. It reads L's
and E's items only: the confirmation samples are the revision's test and are never opened here.
Each item's sentence is the text the judges saw between the marks, the target included (a matched
target is a known word). Three kinds of detector, none given the decade, the field or the source:

- **features:** logistic regression over counts of the sentence's boundary and character signals,
  its unknown words against three word lists (spaCy's dictionary; the dictionary plus the words of
  20 or more kept works; the dictionary plus the words of 20 or more kept works of the 2010s and
  2020s), its length, and its character-shape n-grams (each letter replaced by its class, so no
  vocabulary is read), hashed and weighted by TF-IDF;
- **a decision model:** the codebook's damage question asked about the sentence
  (`judge_ollama.build_damage_question`), one model on the card at a time;
- **both:** the features plus the decision model's probability.

Trained detectors are cross-fitted over the junk call's five folds by source
(`review.junk_calls.build_folds`), trained on L's and E's other folds, and every figure is read on
L's held-out scores. For each detector: the area under the ROC curve (AUC), over L and inside
decades (weighted by each decade's damaged count); the AUC by thirds of sentence length; and the
mostly-damaged cut (the lowest score where at least half of the sentences at or above it are
marked damaged), with the share of damaged sentences found at it and the share flagged per decade.

The choice was fixed before the run: a detector qualifies with an AUC of at least 0.78 on L and
0.73 inside decades; among those the one that finds the most damaged sentences at its cut wins,
and within 2 points the cheaper wins (features, then a decision model, then both). Under 40% found,
a fine-tuned encoder is tried next.

Prints and writes rates only. Run on the runner from the repository root, with its Ollama server
up: `python scripts/evidence/damage_detectors.py OUT [--host HOST]`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from spacy.lang.en.stop_words import STOP_WORDS

from interpretant.catalog.abstracts import abstracts_parts
from interpretant.catalog.config import CatalogConfig, read_catalog
from interpretant.catalog.junk_gate import load_junk_labels
from interpretant.corpus.dictionary import is_dictionary_word
from interpretant.pipelines.build_junk_gate import WordCountJob, count_words_in_part, load_sources
from interpretant.pipelines.judge_ollama import (
    Transport,
    ask_question,
    build_damage_question,
    build_http_transport,
    generate_item_answer,
    unload_model,
)
from interpretant.pipelines.progress import SILENT
from interpretant.pipelines.workers import map_parts, worker_pool
from interpretant.review.junk_calls import build_folds, build_sources
from interpretant.review.junk_gate import CLOSE_MARK, OPEN_MARK
from interpretant.review.ocr_damage import WORD, build_corpus_words

SAMPLE = Path("data/review/junk_gate/sample")
CODEBOOK = Path("curated/judging/junk_gate/prompt.md")
TRAINING_SETS = ("labelled", "enrichment")
MODELS = ("d3-2b-16k", "pplx-decider-flash:4b")
KEEP_ALIVE = "5m"
FOLDS = 5
PROCESSES = 10
# The word lists: lower-case words of this many letters, in this many kept works
MIN_LETTERS = 3
MIN_KNOWN_WORKS = 20
CLEAN_DECADES = ("2010", "2020")
# The feature model's settings
REGULARISATION = 0.3
SHAPE_NGRAMS = (2, 5)
SHAPE_FEATURES = 2**18
# The mostly-damaged cut: at least this share of the sentences at or above it are marked damaged
DAMAGED_SHARE = 0.5
# The choice (fixed before the run)
AUC_FLOOR = 0.78
INSIDE_DECADES_FLOOR = 0.73
FOUND_FLOOR = 0.40
CHEAPER_WITHIN = 0.02
TOP_SHARES = (0.02, 0.05, 0.10)

_STOP_THEN_CAPITAL = re.compile(r"[a-z][.;:!?][\"”’')\]]*\d{0,3}[A-Z]")
_COMMA_THEN_LETTER = re.compile(r"[^\W\d_],[^\W\d_]")
_DIGITS_AFTER_WORD = re.compile(r"[a-z]{3,}\d{1,2}(?!\w)|[a-z]\d+[A-Z]")
_CAPITAL_INSIDE = re.compile(r"[a-z][A-Z]")
_DOUBLED_SPACES = re.compile(r"[^\S\n]{2,}")
_SPACE_BEFORE_PUNCTUATION = re.compile(r" [,.;:!?’']")
_HYPHEN_SPACE = re.compile(r"[a-z]- [a-z]")
_ODD_SYMBOL = re.compile(r"[^\w\s.,;:'\"()\-–—?!%/&\[\]’‘“”]")
_REPEATED = re.compile(r"([^\s.\d])\1\1")
_WORD_PAIR = re.compile(r"(?<![^\W\d_])([^\W\d_]+) ([^\W\d_]+)(?![^\W\d_])")
COUNT_NAMES = (
    "words",
    "characters",
    "unknown_dictionary",
    "unknown_dictionary_share",
    "unknown_corpus",
    "unknown_corpus_share",
    "unknown_clean",
    "unknown_clean_share",
    "joined_pairs",
    "stop_then_capital",
    "comma_then_letter",
    "digits_after_word",
    "capital_inside",
    "doubled_spaces",
    "space_before_punctuation",
    "hyphen_space",
    "odd_symbols",
    "repeated_characters",
    "single_letters",
    "letter_digit_words",
    "later_capitals",
    "capital_stop_words",
    "digits",
    "short_words",
    "longest_word",
)


@dataclass(frozen=True)
class WordLists:
    """The corpus's known lower-case words: of every kept work, and of the clean decades' works."""

    corpus: frozenset[str]
    clean: frozenset[str]


@dataclass(frozen=True)
class Items:
    """L's and E's items in one order: what the detectors read and what they are scored against."""

    sentences: list[str]
    damaged: NDArray[np.bool_]
    in_labelled: NDArray[np.bool_]
    own_prose: NDArray[np.bool_]
    decades: NDArray[np.int64]
    folds: NDArray[np.int64]
    first_scores: NDArray[np.float64]


def count_signals(sentence: str, lists: WordLists) -> list[float]:
    """The sentence's counts, in the order of ``COUNT_NAMES``."""
    tokens = sentence.split()
    words = WORD.findall(sentence)
    lower = [word for word in words if len(word) >= MIN_LETTERS and word.islower()]
    unknown_dictionary = sum(len(word) >= 2 and not is_dictionary_word(word) for word in words)
    unknown_corpus = sum(
        word not in lists.corpus and not is_dictionary_word(word) for word in lower
    )
    unknown_clean = sum(word not in lists.clean and not is_dictionary_word(word) for word in lower)
    return [
        len(tokens),
        len(sentence),
        unknown_dictionary,
        unknown_dictionary / max(len(words), 1),
        unknown_corpus,
        unknown_corpus / max(len(lower), 1),
        unknown_clean,
        unknown_clean / max(len(lower), 1),
        count_joined_pairs(sentence),
        len(_STOP_THEN_CAPITAL.findall(sentence)),
        len(_COMMA_THEN_LETTER.findall(sentence)),
        len(_DIGITS_AFTER_WORD.findall(sentence)),
        len(_CAPITAL_INSIDE.findall(sentence)),
        len(_DOUBLED_SPACES.findall(sentence)),
        len(_SPACE_BEFORE_PUNCTUATION.findall(sentence)),
        len(_HYPHEN_SPACE.findall(sentence)),
        len(_ODD_SYMBOL.findall(sentence)),
        len(_REPEATED.findall(sentence)),
        sum(len(word) == 1 and word not in "aAI" for word in words),
        sum(
            any(c.isalpha() for c in token) and any(c.isdigit() for c in token) for token in tokens
        ),
        sum(token[:1].isupper() for token in tokens[1:]),
        count_capital_stop_words(tokens),
        sum(character.isdigit() for character in sentence),
        sum(len(word) <= 2 for word in words),
        max((len(word) for word in words), default=0),
    ]


def count_joined_pairs(sentence: str) -> int:
    """Neighbouring words that join into a dictionary word of 6 letters or more (*rail way*).

    A pair counts when a half is 3 letters or fewer or is not itself a dictionary word, so two
    ordinary words that happen to join (*over view*) are not read as a split word.
    """
    count = 0
    position = 0
    while match := _WORD_PAIR.search(sentence, position):
        first, second = match.group(1), match.group(2)
        joined = first + second
        suspicious = (
            min(len(first), len(second)) <= 3
            or not is_dictionary_word(first)
            or not is_dictionary_word(second)
        )
        if len(joined) >= 6 and second.islower() and suspicious and is_dictionary_word(joined):
            count += 1
        # The second word can be the first of the next pair
        position = match.start(2)
    return count


def count_capital_stop_words(tokens: Sequence[str]) -> int:
    """Capitalised stop words right after a word with no stop before them (a lost full stop)."""
    return sum(
        current[:1].isupper()
        and current.lower().strip(".,;:") in STOP_WORDS
        and current != "I"
        and previous[-1:].islower()
        for previous, current in pairwise(tokens)
    )


def build_shape(sentence: str) -> str:
    """The sentence, each letter replaced by its class: ``a`` lower, ``A`` upper, ``9`` digit."""
    return "".join(
        "9" if c.isdigit() else "A" if c.isupper() else "a" if c.isalpha() else c for c in sentence
    )


def find_mostly_damaged_cut(
    scores: NDArray[np.float64], damaged: NDArray[np.bool_]
) -> float | None:
    """The lowest score where at least half of the sentences at or above it are marked damaged.

    None when no score has that many damaged sentences at or above it.
    """
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]
    shares = np.cumsum(damaged[order]) / np.arange(1, scores.size + 1)
    ends_a_score = np.append(ordered[1:] != ordered[:-1], True)
    reaching = np.flatnonzero(ends_a_score & (shares >= DAMAGED_SHARE))
    return float(ordered[reaching[-1]]) if reaching.size else None


def describe(scores: NDArray[np.float64], items: Items, rows: NDArray[np.bool_]) -> dict[str, Any]:
    """A detector's figures on the chosen rows of L (see the module's text)."""
    values, damaged, decades = scores[rows], items.damaged[rows], items.decades[rows]
    lengths = np.array([len(items.sentences[row].split()) for row in np.flatnonzero(rows)])
    inside = [
        (roc_auc_score(damaged[decades == decade], values[decades == decade]), n)
        for decade in sorted(set(decades.tolist()))
        if 0 < (n := int(damaged[decades == decade].sum())) < int((decades == decade).sum())
    ]
    thirds = np.digitize(lengths, np.quantile(lengths, [1 / 3, 2 / 3]))
    cut = find_mostly_damaged_cut(values, damaged)
    flagged = values >= cut if cut is not None else np.zeros(values.size, dtype=bool)
    order = np.argsort(-values, kind="stable")
    return {
        "sentences": int(values.size),
        "damaged": int(damaged.sum()),
        "auc": round(float(roc_auc_score(damaged, values)), 4),
        "auc_inside_decades": round(
            sum(auc * n for auc, n in inside) / sum(n for _, n in inside), 4
        ),
        "auc_by_decade": {
            str(decade): round(
                float(roc_auc_score(damaged[decades == decade], values[decades == decade])), 3
            )
            for decade in sorted(set(decades.tolist()))
            if 0 < damaged[decades == decade].sum() < (decades == decade).sum()
        },
        "auc_by_length_third": [
            round(float(roc_auc_score(damaged[thirds == third], values[thirds == third])), 3)
            for third in range(3)
        ],
        "cut": cut,
        "flagged_share": round(float(flagged.mean()), 4),
        "found_share": round(float(damaged[flagged].sum() / damaged.sum()), 4),
        "damaged_share_of_flagged": round(float(damaged[flagged].mean()), 4)
        if flagged.any()
        else None,
        "flagged_share_by_decade": {
            str(decade): round(float(flagged[decades == decade].mean()), 4)
            for decade in sorted(set(decades.tolist()))
        },
        "damaged_share_of_top": {
            str(share): round(float(damaged[order[: int(values.size * share)]].mean()), 3)
            for share in TOP_SHARES
        },
    }


def cross_fit(
    counts: NDArray[np.float64], shapes: Sequence[str], items: Items
) -> NDArray[np.float64]:
    """Each item's held-out probability: scored by a model trained on the other folds' items."""
    scores = np.zeros(len(shapes))
    for fold in range(FOLDS):
        train, test = np.flatnonzero(items.folds != fold), np.flatnonzero(items.folds == fold)
        scaler = StandardScaler().fit(counts[train])
        hasher = HashingVectorizer(
            analyzer="char",
            ngram_range=SHAPE_NGRAMS,
            n_features=SHAPE_FEATURES,
            alternate_sign=False,
            norm=None,
            lowercase=False,
        )
        hashed_train = hasher.transform([shapes[int(row)] for row in train])
        weights = TfidfTransformer(sublinear_tf=True).fit(hashed_train)
        model = LogisticRegression(C=REGULARISATION, max_iter=5000, class_weight="balanced").fit(
            hstack(
                [csr_matrix(scaler.transform(counts[train])), weights.transform(hashed_train)]
            ).tocsr(),
            items.damaged[train],
        )
        hashed_test = weights.transform(hasher.transform([shapes[int(row)] for row in test]))
        scores[test] = model.predict_proba(
            hstack([csr_matrix(scaler.transform(counts[test])), hashed_test]).tocsr()
        )[:, 1]
    return scores


def ask_model(
    transport: Transport, model: str, sentences: Sequence[str], questions: dict[str, Any]
) -> tuple[NDArray[np.float64], float]:
    """The model's probability of damage for each sentence, and its sentences per second.

    Raises:
        SystemExit: if a sentence gets no answer in two attempts.
    """

    def judge(item: dict[str, Any]) -> dict[str, Any]:
        return {"damaged": ask_question(transport, model, item["text"], questions, KEEP_ALIVE)}

    judge({"text": sentences[0]})  # loads the model before the clock starts
    started = time.monotonic()
    probabilities: list[float] = []
    for number, sentence in enumerate(sentences):
        answer, _, problem = generate_item_answer(
            {"id": number, "text": sentence}, judge, time.monotonic
        )
        if answer is None:
            raise SystemExit(f"{model} gave no answer for a sentence: {problem}")
        probabilities.append(answer["damaged"])
    rate = len(sentences) / (time.monotonic() - started)
    unload_model(transport, model)
    return np.array(probabilities), rate


def load_word_lists(catalog: CatalogConfig) -> WordLists:
    """The corpus's known words: of every kept work, and of the clean decades' works alone."""
    parts = abstracts_parts(catalog)
    with worker_pool(PROCESSES) as pool:
        frequencies = map_parts(
            count_words_in_part,
            dict.fromkeys(parts, WordCountJob(catalog, MIN_LETTERS)),
            process_count=PROCESSES,
            progress=SILENT,
            pool=pool,
        )
    clean = [table for part, table in frequencies.items() if part.endswith(CLEAN_DECADES)]
    return WordLists(
        corpus=build_corpus_words(frequencies.values(), min_works=MIN_KNOWN_WORKS),
        clean=build_corpus_words(clean, min_works=MIN_KNOWN_WORKS),
    )


def load_items(catalog: CatalogConfig) -> Items:
    """L's and E's items, by item id, each with its sentence, marks, fold and first OCR score.

    Raises:
        SystemExit: if an item's text marks no sentence.
    """
    labels = {
        item_id: label
        for item_id, label in sorted(load_junk_labels(catalog).items.items())
        if label.set in TRAINING_SETS
    }
    texts: dict[str, str] = {}
    for path in sorted(SAMPLE.glob("batch_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            texts[item["id"]] = item["text"]
    pattern = re.compile(f"{re.escape(OPEN_MARK)}(.*?){re.escape(CLOSE_MARK)}", re.DOTALL)
    sentences: list[str] = []
    for item_id in labels:
        match = pattern.search(texts[item_id])
        if match is None:
            raise SystemExit(f"{item_id} marks no sentence")
        sentences.append(match.group(1))
    works = pl.DataFrame({"work_id": sorted({label.work_id for label in labels.values()})})
    sourced = load_sources(catalog, works)
    fold_of = dict(
        zip(
            sourced["work_id"].to_list(),
            build_folds(build_sources(sourced), folds=FOLDS, depth=0).tolist(),
            strict=True,
        )
    )
    first = pl.read_parquet(catalog.usage_ocr_scores.path).unique(["work_id", "content_key"])
    first_of = {
        (work_id, content_key): score
        for work_id, content_key, score in first.select(
            "work_id", "content_key", "ocr_unknown_share"
        ).iter_rows()
    }
    return Items(
        sentences=sentences,
        damaged=np.array([label.damaged == "yes" for label in labels.values()]),
        in_labelled=np.array([label.set == "labelled" for label in labels.values()]),
        own_prose=np.array(
            [label.verdict != "junk" and label.sentence != "other" for label in labels.values()]
        ),
        decades=np.array([label.decade for label in labels.values()], dtype=np.int64),
        folds=np.array([fold_of[label.work_id] for label in labels.values()], dtype=np.int64),
        first_scores=np.array(
            [first_of.get((label.work_id, label.content_key)) or 0.0 for label in labels.values()]
        ),
    )


def choose(figures: dict[str, dict[str, Any]], order: Sequence[str]) -> dict[str, Any]:
    """The choice fixed before the run, over the detectors from cheapest to dearest (``order``)."""
    qualifying = [
        name
        for name in order
        if figures[name]["auc"] >= AUC_FLOOR
        and figures[name]["auc_inside_decades"] >= INSIDE_DECADES_FLOOR
    ]
    if not qualifying:
        return {"qualifying": [], "chosen": None, "try_encoder": True}
    best = max(figures[name]["found_share"] for name in qualifying)
    chosen = next(
        name for name in qualifying if figures[name]["found_share"] >= best - CHEAPER_WITHIN
    )
    return {
        "qualifying": qualifying,
        "chosen": chosen,
        "try_encoder": figures[chosen]["found_share"] < FOUND_FLOOR,
    }


def main() -> None:
    """Score every detector on L's held-out folds; print and write the figures and the choice."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--host", default="http://localhost:11434")
    options = parser.parse_args()
    catalog = read_catalog()
    items = load_items(catalog)
    lists = load_word_lists(catalog)
    counts = np.log1p(np.array([count_signals(sentence, lists) for sentence in items.sentences]))
    shapes = [build_shape(sentence) for sentence in items.sentences]
    rows = items.in_labelled
    scores: dict[str, NDArray[np.float64]] = {"features": cross_fit(counts, shapes, items)}
    transport = build_http_transport(options.host)
    questions = build_damage_question(CODEBOOK.read_text(encoding="utf-8"))
    rates: dict[str, float] = {}
    for model in MODELS:
        probabilities, rates[model] = ask_model(transport, model, items.sentences, questions)
        scores[model] = probabilities
    for model in MODELS:
        clipped = np.clip(scores[model], 1e-4, 1 - 1e-4)
        logit = np.log(clipped / (1 - clipped))[:, None]
        scores[f"features + {model}"] = cross_fit(np.hstack([counts, logit]), shapes, items)
    order = ["features", *MODELS, *(f"features + {model}" for model in MODELS)]
    figures = {name: describe(scores[name], items, rows) for name in order}
    results = {
        "items": {
            "labelled": int(rows.sum()),
            "enrichment": int((~rows).sum()),
            "word_lists": {"corpus": len(lists.corpus), "clean": len(lists.clean)},
        },
        "settings": {
            "folds": FOLDS,
            "regularisation": REGULARISATION,
            "shape_ngrams": list(SHAPE_NGRAMS),
            "counts": list(COUNT_NAMES),
            "damaged_share": DAMAGED_SHARE,
        },
        "first_score": describe(items.first_scores, items, rows),
        "detectors": figures,
        "own_prose_usages": {
            name: describe(scores[name], items, rows & items.own_prose) for name in order
        },
        "sentences_per_second": {model: round(rate, 1) for model, rate in rates.items()},
        "choice": choose(figures, order),
    }
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.write_text(json.dumps(results, indent=1) + "\n")
    for name in ["first_score", *order]:
        row = results["first_score"] if name == "first_score" else figures[name]
        sys.stdout.write(
            f"{name}: AUC {row['auc']}, inside decades {row['auc_inside_decades']}, "
            f"flags {row['flagged_share']:.1%}, finds {row['found_share']:.1%} of damaged\n"
        )
    sys.stdout.write(f"sentences per second: {results['sentences_per_second']}\n")
    sys.stdout.write(f"choice: {results['choice']}\n")


if __name__ == "__main__":
    main()
