# The preprocessing phase: steps 0–8 to a standard, then a version of record for inference

*Plan of record for agenda 9.2, approved by the author on 2026-11-17. Each step's own document records its pre-registration and results; this file is updated when the plan changes.*

## Context

The author decided on 2026-11-17 (agenda 9.2, `a9017529`) to finish preprocessing and corpus
extraction before any encoding or model. That means the rest of steps 3 and 4 and stages 6–8,
each to a quality bar fixed before it runs.

After step 8, the corpus and the usages table become the version of record that inference starts
from. Later changes stay possible, but each one is deliberate:
- it has a reason in evidence (an audit, the junk gate, a measurement);
- it is recorded as a new version;
- it reruns the steps downstream of it.

**Corpus cleaning and lemma work are not priorities in this phase,** since rounds S1, S1b and L1
found them below the static measurement's noise. They come back if later evidence, for example
from the junk gate or the contextual measures, shows they matter.

Three read-only scouts (code, data on the remote runner, old path) and a design pass informed this plan. So
did a check of the libraries' docs and source (spaCy 3.8.18, Polars 2.1.0, pandera 0.36.0) and of
the literature on preprocessing and usage extraction for semantic change; sources are cited in
the steps that use them.
The author settled four questions on 2026-11-17:
- spellings merge into the corpus's more frequent form;
- the contextual view drops sentences fully covered by removals for any reason (D2);
- the cut-off last sentence of a truncated abstract is flagged, not drawn;
- the old grid commands stay until the static-models step.

**Step 7 (junk gate) gets its own planning pass**; below are only the facts and decisions it
starts from. Step 3 had its own pass on 2026-11-18, recorded under step 3.

## Ground rules for every step

- **Commits.** One logical change per commit, with the gates on each: pytest, mypy, ruff,
  lint-imports, vulture.
  - Pre-registrations go in their own commit, before the data they judge is read.
  - Each data change gets its own `chore(dvc)` lock commit.
- **Fingerprint modules.** Never edit `corpus/annotation.py`, `corpus/attribute_rules.py` or
  `corpus/repair.py`; they are the cache's fingerprint. The transformer annotator must not call
  `build_pipeline`.
- **Runs.**
  - Measured runs happen on the remote runner only, since the Mac's tables are stale. Sync with a
    `git push` to the runner's checkout, then run DVC with `source .venv/bin/activate`.
  - After a `catalog/config.py` change, run `dvc commit -f` on the stages that change cannot
    affect.
  - Live progress, with an update every 2 minutes.
- **Blinding.** No target's drift is read. Held-out words are sealed: never printed, only hashed.
- **Judging.** Audits use calibrated agents (two Sonnet judges and an Opus adjudicator, with the
  prompt and codebook saved under `curated/judging/<step>/`). The author judges a blind
  calibration set, and the agents are accepted at ≥90% agreement. Otherwise the author judges.
- **Audit bars are sampling plans.** Each is a pair (n, c): n items, at most c errors. It is chosen
  from two error rates, one acceptable (AQL) and one that must fail (RQL), each with about 5–10%
  risk of a wrong verdict. Each plan is checked by its curve of pass chance against true error rate
  (NIST/SEMATECH e-Handbook 6.2.2), and rates are reported with Wilson intervals (Brown, Cai and
  DasGupta 2001). Per-word checks are screening: a failed word gets reviewed, not the whole step
  failed.
- **spaCy use** (checked against spaCy 3.8's source and docs):
  - rulers and matchers are built on the documents' own `spacy.blank("en").vocab`, since a bare
    `Vocab()` silently breaks `LOWER` matching and the recogniser;
  - cached NORM is never overwritten, since the small model's recogniser reads it;
  - persistent keys use `hashlib` sha256 (`Expr.hash` is not stable across Polars versions).

## Step 0: leftovers (Mac, docs)

- The datasheet limits and the dated notes in the living docs are already done (`c5ad4171`).
- **`docs(agenda)`:** soften 9.2's wording as in the Context above. After step 8 the corpus is the
  version of record for inference; changes stay possible when evidence calls for them, versioned
  and rerun downstream. Cleaning and lemma work are deprioritised, not closed.
- **`docs(lemma_review)`:** a dated correction. The review's "voted map" was
  `data/processed/lemmas.tsv`, the simplemma-era map (36,726 rows), not the spaCy-voted
  `lemmas_voted.tsv`. It shaped the `disagree` group and the tail check, and is not rerun (round
  L1).
- **Author's decisions:**
  - the push of 40+ commits;
  - `~/interpretant-old` on the remote runner;
  - devlog 07;
  - where the loose label files go (`data/sense_lists/round_a_prime_v2_draft.toml`, rounds E and
    Q).
- **Before step 1 on the remote runner:** check `dvc status` is clean (R_B `daadb4ed`), and copy R_B aside
  as `data/interim/static_view_r_b` for step 4's alignment check.

## Step 1: the word table (`curated/words.tsv`, 4.7)

1. **`feat(scripts)`:** `scripts/evidence/word_table_draft.py` runs on the remote runner in about 5 min. Per
   candidate word it reports:
   - part-of-speech shares (coarse and fine) over kept works, with the exceptions applied;
   - counts and part-of-speech shares per decade, since a change in a word's syntactic role gets
     read as semantic change (Kutuzov, Velldal and Øvrelid 2022);
   - 10 seeded examples of each minority reading at ≥5%;
   - the phrase targets' spaced and hyphenated counts.
2. **`feat(catalog)`:** `catalog/words.py`, with `Word(lemma, pos, match: Literal["lemma","form"],
   held_out: bool)` and `load_words(catalog)`.
   - Validators: lowercase; letters, space or hyphen only; unique lemma; a UPOS tag.
   - Plus the catalog entry, the `CatalogConfig` field and tests.
3. **`data(curated)`:** `curated/words.tsv` after the author's approval, then the exceptions
   invariant test pointed at it.
4. **Held-out set,** if drafted now (recommended): Claude drafts about 40 words with evidence, as
   in 6.2. The author reviews them. They are sealed with a hash.

**Bar:** the author approves the table. The held-out column is fixed before step 6 runs and
before any target result is read.

**Decisions at this step:**
- **Which words.** The 32 single-word and 7 phrase static targets; the contextual words
  (*attention*, *prompt*, *platform*, *alignment*, *hallucination*, *transformer*, *cloud*,
  *embedding*); the stable checks (*component*, *having*); and the six-word shortlist (open
  question in 4.7).
- **The part-of-speech rule: one tag per word, or a set of accepted tags.** Data to decide on:
  - *embodiment* is 55% ADJ, which is tagger error;
  - PROPN appears on capitalised common nouns: *intelligence* 17%, *sign* 10%;
  - *learning* is 37% VERB, *control* 23%, *experience* 19%, *medium* 21% ADJ.
- **Phrase-target forms** (*information-processing*, 465 hyphenated).
- **`data/words_of_interest.txt`** stays frozen as the list that rounds S1, S1b and L1 used.

## Step 2: spellings (3.4), and retiring the safe part of the old path

**Design.** `corpus/spelling.py::spell(word, spellings)` maps each hyphen segment one-for-one after
`fold`, so token starts stay aligned.
- `static_tokens` applies it to the written token, whether that is a lemma or the text.
- Step 6 applies it to the folded lemma used for matching.
- The table is spaCy's `lexeme_norm`, recovered by probing with the corpus's types, filtered, and
  saved as `curated/spellings.tsv`, with `corpus/lemmas.py::american` as the backstop for derived
  words.
- The filter drops: Title duplicates; keys or values with stray spaces; about 16 informal norms
  (*cos*, *thx*); wrong pairs (*gases*, *buses*, *storey*, *tonne*, *analyses → analyzes*);
  values without a letter; and any key that is a word-table lemma.
- **Direction (the author):** each pair merges into the corpus's more frequent form, so *dialogue*
  stays and *behaviour* becomes *behavior*. Targets keep the word table's spelling.
- **Compound variants** (spaced, hyphenated, solid) move to step 3.

**Commits:**
1. `corpus/spelling.py` with `spell`, `build_spelling_candidates` and `find_mapped_words`, plus
   tests.
2. `scripts/evidence/spelling_table.py` on the remote runner, in 3–5 min.
3. `docs/spellings.md`, the pre-registered bar.
4. `catalog/spellings.py` with `Spelling(form, standard, source)` and validators (no chains, the
   standard has a letter), plus the catalog entry.
5. `curated/spellings.tsv` once the bar passes.
6. A test that no word-table lemma is a spelling form and that no standard merges two lemmas.
7. `static_tokens(doc, spellings)`. `_PartJob` carries the spelling tuple; `dvc.yaml` gets the new
   dependencies. The rebuild runs in step 4.
8. The exceptions builder drops the 10 spelling-only `hyphen_rule` rows (e.g. *edge-colourings*)
   and *hypothesises*, and reads its targets from `words.tsv`. The TSV is regenerated in a separate
   commit.
9. **Retirement,** in order, each with its tests:
   - (a) Rewrite `tests/test_pipeline.py` to start at the grid commands.
   - (b) Move `sample_chunks` into `embedding/grid.py`.
   - (c) Remove `corpus phrases` and `corpus/phrases.py`.
   - (d) Remove `corpus lemmas votes|learn|apply` and `LemmaMap`, `normal_form`,
     `learn_lemma_map` (the protected list). Keep `voted_lemma`, `lemma_votes`, `read_overrides`,
     `american` and `_lemmatizer`.
   - (e) Remove `corpus audit` and all of `audit.py` except `load_target_words`.
   - (f) Remove `corpus openalex ingest` and `files.py`.
   - (g) Update `CLAUDE.md`, the README, the dated notes and the agenda ticks.

   **Kept:**
   - the grid commands, until the static-models step (the author);
   - `openalex download`, `OpenAlexSource`, `drift/senses.py`;
   - **`preprocess_text` and `TARGET_VARIANTS`.** Live sampling scripts and `lemma_votes` use
     them, and removing them changes seeded draws in 3 of 96 raw cells. They retire with those
     scripts (agenda 1b).

The map applies to the written form after the lemma, because spaCy's lemmas are not
spelling-normalised (*organisations* → *organisation*).

**Evidence:**
- **Merging is supported.** Unmerged variants get separate, noisier vectors and split counts
  (Nguyen and Grieve 2020); merging variants improved term recognition (Nenadic, Ananiadou and
  McNaught 2004).
- **The British/American mix drifts across decades** (Gonçalves et al. 2018), which is a confound
  for diachronic work.
- **No study settles the direction,** but one corpus-wide choice is what matters, and the author's
  rule is one.
- **Pairs that differ in meaning between varieties** (*programme*/*program*, *cheque*/*check*) go to
  the census for a decision. Whether to also use the `breame` list's flags for such pairs (a small
  Apache-2.0 package) is the author's call before anything is installed.

**Bar (pre-registered):**
- A seeded 150 pairs (75 weighted by tokens, 75 uniform over types), passing with ≤3 wrong.
  AQL 1% passes 94% of the time; RQL 5% passes 5%. (The earlier 100/3 plan passed a 5% error rate
  26% of the time.)
- A census, with errors fixed one by one: every pair touching the word table, the top 50 by
  tokens, and the about 150 reversed-direction pairs.
- Judged by agents calibrated on 30 pairs the author judges blind.
- The "no target mapped away" test passes.

## Step 3: compound variants (3.4), and no phrase list (3.5)

*Planned in its own pass and decided by the author on 2026-11-18. Three scouts (code, data on
the remote runner, literature and library docs) and a design pass informed it. The audit's pre-registration
and results go in `docs/compounds.md`.*

**Decisions:**
1. **No phrase list.** Single words stay unjoined in the static view. The 7 phrase targets are
   studied only in the contextual pipeline (agenda 3.5). The evidence:
   - The main semantic-change studies and SemEval-2020 join no phrases; they change only the target
     tokens (Schlechtweg et al. 2020; Dubossarsky et al. 2019).
   - Joining changes the vectors of the words inside the phrases (Camacho-Collados and Pilehvar
     2018), and no study shows it helps diachronic measures.
   - A list would need a large review: 13,940 noun-phrase candidates occur at least 100 times, and
     their ranking mixes terms with stock phrases (*present study*, *other hand*). C-value
     precision falls past the top few thousand (Zhang et al. 2008); the best TermEval 2020 system
     reached F1 46.7.
2. **Compound variants are merged, all three forms.** The hyphenated, solid and spaced forms of one
   two-part compound become the form the corpus uses most often, counted over kept works for the
   whole corpus (Nenadic et al. 2004; spelling normalisation as in VARD2 and CCOHA). A word-table
   lemma keeps its own spelling. Each merged family's share per decade is reported, since the
   spelling shift is a finding in its own right (the Shorter OED dropped some 16,000 hyphens in
   2007; Sun and Baayen 2021 find hyphenated compounds persist).
3. **Spaced forms merge only as noun-noun compounds.** A spaced pair counts and merges only where
   both tokens are tagged NOUN or PROPN, are adjacent in the document and in one sentence:
   - *data base*, *web site* and *user interface* merge;
   - *is a*, *would be* and *how to* never do;
   - nor do adjective-first pairs (*long term*, *high level*, *real time*): before a noun the
     hyphen is grammar, not spelling.

   Hyphen and solid pairs merge whatever their first part (*on-line*, *online*).
4. **Targets are guarded.** A spaced pair containing a word-table lemma never merges, and no lemma
   is written away. Splits that add target tokens are allowed and reported per target
   (*user-interface* becomes *user interface*).
5. **One entry per spaCy token.** This replaces the span column first planned, so the view stays
   aligned with R_B:
   - a merged spaced pair writes its standard in the first token's entry and `""` in the second's;
   - a token whose standard is spaced writes it with its space;
   - a hyphen and solid pair rewrites the entry.

   Lines for the static models drop `""` and split entries on spaces
   (`corpus/cell_versions.segment_words`).
6. **The map is audited like the spellings:**
   - a seeded sample of 150 pairs passes with at most 3 wrong;
   - the census is fixed one by one;
   - two Sonnet judges and an Opus adjudicator use a saved prompt, judging at the word level;
   - the author judges 30 sample pairs blind, and the agents are accepted at 27 or more of 30.

**Design.**
- **Order in `static_tokens(doc, spellings, compounds)`:**
  - each token is folded, spelled per hyphen segment, then rewritten whole by the one-token
    compound map;
  - spaced pairs then merge left to right without overlaps, looked up on the spelled words and
    gated on the two tokens;
  - accented tokens are left alone by both passes.
- **`corpus/compound_spelling.py`** holds the gate (`is_noun_compound`), the map and the invariant
  check, shared by the view, the builder and the audit so all three count the same thing.
- **The map** is `curated/compounds.tsv` (`form`, `standard`, `source`), loaded by
  `catalog/compounds.py`. Its validators:
  - two letter-only parts joined by a hyphen, a space or nothing;
  - the same letters on both sides;
  - no chains, and one standard per family.
- **The builder** `scripts/evidence/compound_table.py` counts each family's forms over kept works
  per decade (2–4 min on the remote runner). Its filters are recorded with their reasons:
  - letter codes (fewer than 4 letters, Roman-numeral or vowelless segments);
  - three-part tokens, reported but not paired;
  - spaced forms whose share passing the gate is under 0.5;
  - anything touching a word-table lemma.
- **The audit's scripts copy the spelling audit's** (the second occurrence is copied, not
  abstracted).

**Facts (data scout, 2026-11-18, kept works):**
- 1,296 compounds occur both hyphenated and solid (each form at least 20 times); 2,845 both
  hyphenated and spaced, the spaced counts swollen by syntax; 290 in all three forms.
- The largest hyphen and solid pairs are line-break remnants (*re-search* 42 against *research*
  173,445; *meth-od*, *in-formation*).
- A seeded sample of 30 such pairs held 28 real variants (*pre-test*, *non-profit*) and 2 letter
  codes. About 50–60 of the 1,296 are letter codes.
- None of the 7 phrase targets has a solid form.

**Left out, counts reported:**
- three-part compounds (*state-of-the-art*);
- forms under the floor of 20;
- accented tokens;
- adjective-first spaced and hyphenated pairs.

Solid forms are not spelled per segment, so *colourblind* and *color-blind* fall in separate
families.

## Step 4: the full static view

**Commits:**
- `scripts/evidence/static_view_check.py`, comparing the new view with the R_B copy.
- The bar, committed first.
- `dvc repro build_static_view` (5–9 min with the check), then the lock commit. Then the results
  and the datasheet updated (spellings, compounds, the entry convention of step 3).

**Bar:**
- **Alignment:** 100% of works have the same starts as R_B, so the same entry counts.
- **Changes explained:** 100% of changed entries come from the maps (a spelling, a one-token
  compound, or a merged standard followed by `""`). A rewrite the maps call for but the new view
  did not apply is allowed only in accented tokens, as the text shows.
- **Targets:**
  - Each single-word target's word count equals R_B's plus the tokens spelled or compounded into
    it.
  - No target token of R_B changes.
  - Zero merged pairs hold a word-table lemma; held-out words are reported as a count.
- **Straddles** (a merged pair cut by a removal) are reported.
- **Spot check:** 80 changed entries in context, at most 1 wrong. A 0.5% error rate passes 94% of
  the time; 5% passes 9%.
  - The entries are drawn from kept works, outside removed ranges, by the smallest sha256 of
    (seed 20261126, work id, start).
  - They are judged by the two Claude Sonnet judges and the Claude Opus adjudicator, with
    `curated/judging/static_view/prompt.md` (added 2026-11-18, before the rebuild). The author
    calibrated these judges on the compound audit, where they agreed with the author on 30 of 30.
  - The items quote corpus text and stay out of git; the key and the verdicts go in
    `data/review/static_view/`.

**Results (2026-11-18).**
- **The run.** The view was rebuilt on the remote runner at code `e937c9f0` in 132 s: 705,283 documents and
  104,176,115 entries, the same as R_B. The lock is `8fad6e8f`, the run record `43e4897f`. The
  other stages were re-committed unchanged first, since `catalog/config.py` only gained the map
  paths. The check (`scripts/evidence/static_view_check.py`, code `e62fb8f4`; summary in
  `data/review/static_view/summary.json`) ran in 25 s.
- **Alignment passes.** Every work is in the same part with R_B's starts.
- **Changes explained passes, with one source the bar did not name.**
  - 263,582 entries are rewritten (a spelling or a one-token compound), 29,415 are split and
    34,276 pairs are merged, all as the maps say.
  - All 437 rewrites left unapplied are in accented tokens.
  - 14 entries change for another reason: the seven exception rows dropped in step 2
    (`docs/lemma_review.md`, 2026-11-17) had kept a plural or *-s* verb unlemmatised. Examples are
    *four-colourings* and *re-singularises*. Without them, the view writes spaCy's lemma, spelled
    (*four-coloring*), as its rule for plural nouns and *-s* verbs says. The change was intended in
    step 2; the bar named only the maps.
- **Targets pass.**
  - No target entry of R_B changes, and no merged pair holds a word of the table. No held-out word
    is affected.
  - Over kept works, with removed ranges skipped, the targets gain words: *behavior* 16,876 (from
    *behaviour*), *information* 710, *learning* 460, *user* 367, *interface* 316, *image* 213,
    *attention* 167, *system* 152, *feedback* 146, and 10 more under 100.
- **Straddles:** none.
- **Reconciliation** (kept works, removed ranges skipped):
  - Merges: 33,432 against the builder's 33,461. The 29 short are overlaps, where an earlier merge
    took the first word (*amyloid beta* before *beta protein*, *family work* before *work life*).
  - One-token rewrites: 126,767 against 126,765.
- **The spot check passes.** Both judges called all 80 entries right: 64 rewrites, 8 merges and 8
  splits. With no disagreement, the adjudicator was not needed.

## Step 5: the contextual sentence view (2.2)

**Rule (the author):**
- A sentence of a kept work is excluded when every non-space character lies inside removal ranges
  (D2: 125,398 sentences, 2.9%).
- Partly covered sentences stay whole, so offsets don't move.
- A mention inside a removed range is never a usage (115 target tokens).
- The last sentence of a truncated work is marked `cut_off` (64,813 works; 1.18% of target
  mentions). It stays in the view and in the usages table, but is not drawn.
- Sentences of undetermined language (37,141) and the 1,603 malformed works are kept, with their
  language and length recorded.

**Commits:**
1. The rule and the audit's bar, as docs.
2. `corpus/sentence_view.py`, with `build_sentence_view(abstracts) -> pl.DataFrame`. One row per
   sentence: `work_id, sentence_number, start, end, language, confidence, word_count, exclusion
   (null|removed|cut_off)`. Plus `is_inside_removal(start, end, removals)` and tests.
3. `catalog/sentence_view.py`, with a pandera check (unique `(work_id, sentence_number)`) and the
   entry `data/processed/sentence_view`.
4. `pipelines/` and `cli/build_sentence_view.py` and the DVC stage. Run on the remote runner (1–2 min), then
   the lock commit.
5. `scripts/review/sentence_audit.py`, then the results.

The input is the abstracts table, which already holds sentence boundaries and per-sentence
languages identical to the sentences table (4,584,443 rows).

**Bar:**
- **Cut precision:** 50 abstracts (6–7 per decade), every cut judged, precision ≥98%.
- **Boundaries:** 150 eligible target sentences (about 19 per decade), ≤5 with a wrong boundary.
  AQL 2% passes 92% of the time; RQL 7% passes 4%.
- **Why the boundary audit matters.** spaCy's general model has done poorly on abbreviations in
  scientific text: 88% of GENIA sentences right against 97% for scispaCy (Neumann et al. 2019);
  Sadvilkar and Neumann 2020 report the same pattern. The pass added abbreviation special cases,
  so the audit decides. If it fails, the failing cases are compared with pySBD or scispaCy (a
  dependency decision for the author), applied to the contextual view only, not the cache.
- **"Fully covered"** is computed on non-space characters against the merged removal ranges
  (Polars: merge the ranges per work, then `join_asof`), because a sentence can span two adjacent
  ranges.
- **Judges:** agents calibrated on run 3's 50 abstracts the author judged
  (`data/review/run3/verdicts.jsonl`), at ≥45/50 agreement. This also closes 4b's postponed
  sentence re-check.

**Results (2026-11-18)** are in `docs/sentence_view.md`. The audit failed at first (cut precision
97.8% on the author's curtailed inspection); merge rules found by scanning every cut, and a split
rule for breaks the pass missed after capitals, brought it to 98.3% precision, 0 of 80 wrong joins,
1 of 80 wrong splits and 0 of 150 wrongly bounded target sentences over five rounds of fresh agent
audits. The agents' verdicts stand by the author's decision after two recalibrations fell one short.
OCR correction was left to step 7.

## Step 6: matching and the usages table (4.1–4.6), in `src/interpretant/usages/`

**Layers:** `pipelines > review > usages > corpus > catalog`. `usages` goes in the catalog's
forbidden list, and agenda 8.1 is updated (it named `corpus/target_matching.py`).

**Commits:**
1. **Docs.** `docs/usages_audit.md`, plus the saved judge prompt and codebook. It pre-registers the
   model comparison (4.9) and the matching audit.
2. **The layer** in import-linter.
3. **`usages/identifiers.py`:**
   - `build_content_key(sentence, start, end)` = sha256 of `"{start}:{end}:{sentence}"`, first 20
     hex characters (the old `key_of` scheme);
   - `build_draw_key(seed, work_id, word, content_key)`, sha256 over all four. The word is in the
     key so different words' draws are independent: Kohavi et al. (2009) found correlations unless
     the experiment's id was hashed with the unit's. A chi-square check confirms the draws are
     uniform.
4. **`usages/target_matching.py`:**
   - `TargetMention(word, token_index, start_char, end_char, compound, position)`;
   - `build_target_matcher(vocab, words, spellings)` and `match_targets(doc, matcher)`;
   - a word matches by (spelled lemma = word) OR (spelled folded form = word), so VBG *learning*
     is kept as a row, except words matched by form only (*having*);
   - a `LOWER` regex rule for hyphen parts (4.2);
   - token patterns for phrase targets (modifier `LOWER` plus head lemma, and the hyphenated
     form), which handle inflected heads;
   - tests: *media* stays apart from *medium*, *behaviour* is found as *behavior*, *self-attention*,
     *neural networks*.
5. **`usages/entities.py`:**
   - before recognition, `doc.set_ents([], default="missing")`, since existing O labels block every
     prediction;
   - the small model's `ner` on `span.as_doc()`; its tok2vec is its own, so no re-tagging;
   - **sentence context.** Entities are recognised on the target sentence alone, as agenda 4.1
     decided from its own measurement (99.87% agreement with the whole abstract on 15,018
     mentions). The literature finds that document context helps (Luoma and Pyysalo 2020;
     Schweter and Akbik 2020), so the model comparison re-checks sentence against abstract on its
     sample;
   - **the transformer gets one sentence per `Doc`,** since it has no sentence splitter (`doc.sents`
     raises E030 without one);
   - the transformer path: `spacy.load("en_core_web_trf", exclude=["parser"])` on a `Doc` built
     from the cached tokens, then the exceptions ruler (it has no `senter`, so it never goes
     through `build_pipeline`);
   - `require_entity_annotation(doc)`, which raises `MissingEntityAnnotationError`.
6. **`usages/usage_selection.py`:**
   - `is_in_scope(pos, word, entity_label, name_labels)`;
   - `draw_mentions(usages, *, seed)`: the smallest draw key per (work, word), among in-scope
     mentions in eligible sentences (not `cut_off`);
   - invariant tests: adding or removing abstracts, reordering rows or adding words changes no
     other draw.
7. **`catalog/usages.py` and `usages/checks.py`:**
   - the columns of 4.6, plus `sentence_exclusion, is_in_scope, is_drawn, model, static_token`;
   - a pandera schema: unique (work_id, word, content_key), ordered offsets, 20-hex keys;
   - `check_usages_against_text`.
8. **The stage.** `pipelines/` and `cli/build_usages.py` (`--field`, `--decade`); the
   `params.yaml` section `build_usages: {seed, model, name_labels}`; the DVC stage depending on the
   cache, abstracts, sentence view, static view, words, spellings and exceptions. The small model
   runs in workers; the transformer runs in the main process on the GPU.
9. **`scripts/evidence/model_comparison.py` (4.9):** 300 mentions per word, seeded and stratified
   over decades, plus 50 disagreements judged. Then the decision, set in `params.yaml`.
10. **`scripts/review/usages_audit.py`** on 8 development parts, then the results and fixes. Any
    `words.tsv` change needs the author.
11. **After step 7's pre-registration:** the full `dvc repro build_usages`, then the lock and
    counts per word × decade (matched, in scope, drawn), with no drift read.

**Bars (pre-registered):**
- **Model:** switch to the transformer if more than 2% of sampled usages, pooled, change their
  in-scope flag or lemma.
- **Precision:**
  - pooled over 20 drawn in-scope usages per word, about 800 items, passing with ≤23 errors. AQL 2%
    passes 96% of the time; RQL 4% passes 6%;
  - per word, ≤2 errors in 20 as screening (a word with a true 5% error rate still passes 93% of
    the time), so a failed word is reviewed;
  - 10 out-of-scope matches per word, where 3 or more wrongly excluded sends that word's tag rule
    back.
- **Recall:**
  - an independent regex (forms, plurals, British spellings, hyphen parts) is compared with the
    matcher;
  - 20 regex-only hits per word are judged;
  - missed mentions ≤2% per word and ≤1% pooled.
- **Judges:** calibrated agents, with 60 items the author judges blind (about 2,500 agent
  judgements).

**Evidence from the literature that the step uses:**
- **Part of speech.** The SemEval-2020 and DWUG benchmarks join each English target with its
  part of speech and take sentence-level uses (Schlechtweg et al. 2020, 2021).
- **Names.** A part-of-speech tag alone lets name uses through (Martinc et al. 2020, *lane* in
  *Rose Lane*), and names inflate change scores (Kutuzov, Velldal and Øvrelid 2022). So the entity
  check stays, with a sensitivity check with and without name-filtered uses.
- **One use per abstract.** Benchmarks don't do this, but corpus linguistics supports it: repeat
  mentions in one text are strongly dependent (Church 2000; Lijffijt et al. 2016).
- **Compounds.** No published precedent marks only part of a compound, so compound uses are
  flagged and results reported with and without them (4.2 already allows this).

**Decisions at this step:**
- **Short sentences.** The benchmarks require at least 10 tokens per use. The usages table records
  sentence length, and whether very short sentences leave the draw is decided with the data in
  step 6's pre-registration;
- a stratified comparison sample or one field (4.9 says one field; the sample is recommended);
- the name labels (proposed: PERSON, NORP, FAC, ORG, GPE, LOC, PRODUCT, EVENT, WORK_OF_ART, LAW,
  LANGUAGE);
- the seed.

**Retires here:**
- the two `key_of` copies (`scripts/build_vector_store.py`, `scripts/review/build.py`): done
  2026-11-21, both scripts take `build_content_key`, which hashes the same text, so no stored key
  changes;
- the old store layout once nothing reads it.

`pilot_labellers.usage_id` moved to the store's rebuild (the author, 2026-11-21): it keys the
committed labels in `data/labels/pilot/`, and the whole script is deleted when the store is rebuilt
(agenda 1b), so re-keying those labels first would gain nothing.

`drift/senses.py`, `preprocess_text` and `TARGET_VARIANTS` go when their scripts are replaced
(agenda 1b).

## Step 7: the junk gate (its own planning pass, committed before step 6's full run)

**Facts:**
- Corpus junk is 8% (5–13%; 16 of 200).
- No per-record junk labels exist except run 3's 250 rows.
- The calibrated judges' setup was never saved (no prompt, no codebook; the 7 overturned verdicts
  exist only as prose).
- The unit is the record behind each drawn usage. 57% of abstracts hold a target, so each unique
  record is judged once.
- The `anthropic` SDK (in the `labels` extra) allows a scripted judge with saved prompts and raw
  answers.
- **Why the gate is per decade.** A 2026 OpenAlex study (Kim, Holst and Ginis, a preprint) flags
  about 21% of English abstracts before 2000, 12% for 2000–2019 and 6% after. In the old decades
  web-scrape artefacts and bibliographic metadata dominate. Junk that rises in old decades can
  look like semantic change. The study released a classification prompt that the judge setup can
  adapt.

- **OCR damage (the author, 2026-11-18).** No OCR correction before this step. The gate scores
  OCR damage per target usage (for example, the share of its words no lexicon knows) and tests
  whether OCR-heavy usages move J; correction is considered only if they do.
  - OCR errors harm sentence splitting most (van Strien et al. 2020, with spaCy) and degrade
    embeddings (Todorov and Colavizza 2022). No study measures their effect on semantic change
    detection itself.
  - Post-OCR correction gains are modest and uneven: the ICDAR 2019 competition's best English
    result cut character errors by about 11%, and LLM correction helps English more than other
    languages (Kanerva et al. 2025).
  - OCR'd works gather in the early decades, so a correction would itself differ by decade.
  - **The kinds of damage left after preprocessing** (the author, 2026-11-18), which the score
    should catch and a correction would target:
    - full stops lost to OCR, which leave two sentences in one (no rule can find these; a model
      built for text without punctuation, such as Segment Any Text, `wtpsplit`, would be a new
      dependency; `docs/sentence_view.md`);
    - words hyphenated at a line break (*meth- od*, *re-search*), which the word repairs and the
      compound map mend only in part;
    - sentences glued together with no space or stop between them;
    - other OCR noise inside words (*l* for *I*, *rn* for *m*, stray characters).

**Decided in the planning pass of 2026-11-27** (three scouts, a design review and the author's
choices; the pre-registration is `docs/junk_gate.md`, which holds every bar and seed):
- **The checks that need J move to inference.** Step 6 handed this step the drift measures with
  and without capitalised targets, roles and flags, and the test of whether OCR-heavy usages move
  J. Nothing encodes the usages table before the phase ends, so the pre-registration fixes those
  checks and they run at the start of inference, before any target's drift is read.
- **A trained classifier scores every record; judges label only a small set.** Judging 32,000 to
  44,000 records with the Claude judges was priced (about $130–180 through the API) and set aside.
  The judges label about 6,000 records through the API, and a classifier on frozen text vectors
  and surface features scores all the records behind drawn usages.
- **The threshold.**
  - Per decade, from a labelled sample of 500 drawn usages: at most 52 junk, and no decade
    significantly above the other seven.
  - Per word and decade, for cells of at least 100 drawn usages: the classifier flags a cell whose
    junk count is improbably high for its decade, and the judges confirm it on 40 usages, where 9
    or more junk fails it.
- **What failing does.** The cell stays in its comparisons. The usages of the records the
  classifier calls junk are left out for the whole word (or for every word, if a decade fails),
  and the measures are reported with and without them. Cleaning one side of a comparison alone
  could itself look like change.
- **The judges and their calibration.** Two Sonnet judges and an Opus adjudicator through
  `judge-api`. Three bars on run 3's 200 records (agreement, junk found, false junk), the author's
  second look at the disputed records, which stands in for the 7 unsaved corrections, and 30 fresh
  records the author judges blind.
- **OCR damage.** A score per drawn usage's sentence (the share of its words that neither the
  dictionary nor the corpus knows), checked against the judges' damage marks. It is computed in
  the gate's own stage, so step 6's table is not touched.
- **Local models are trialled as judges,** as a comparison that changes no verdict: chat and
  decision models served by Ollama on the runner and on a second machine, compared with the Claude
  judges on the same records for accuracy and speed, alone and in combinations.
- **Storage, sealing and top-ups** as the pre-registration sets them: `curated/judging/junk_gate/`,
  `data/review/junk_gate/`, `data/processed/junk_gate/`; held-out words under their sealed names;
  after a top-up the unchanged classifier scores the new records and the changed cells are gated
  again.

**One contradiction settled.** Agenda 4b and 9.1 say the threshold is pre-registered "before the
usages are drawn". The working table has drawn usages already, and the audits of step 6 sampled
them. The rule that holds is this plan's: the pre-registration is committed before step 6's locked
run and before any record of the gate's population is judged.

**Results (2026-11-28)** are in `docs/junk_gate.md`, "Results"; the plan changed twice, as dated
deviations there.
- **The call.** No single predictor met its bar, and the bar itself could not tell good models
  apart (it equalled the cut-offs' tuning target). The call became "both decision models agree"
  (`d3-2b-16k` screens, Decider Flash confirms): 87 of 100 junk records found and 3,835 of 3,880
  abstracts cleared on L. The classifier and its record vectors were removed.
- **The gate.** It fails by its own rules: the 1950s and 1960s carry significantly more junk
  (about 6% of their usages against 0.3% to 3.7%), and one of the 126 flagged cells fails. So the
  usages of every record called junk are left out for every word: 20,928 of 1,055,201 drawn usages
  (2.0%). Junk is spread over the words of a decade, not gathered in some of them.
- **The OCR check** missed its bar (AUC 0.62) and is revised once: a decision model asked the
  codebook's damage question about each usage's sentence (AUC 0.95 on L), scored over every drawn
  usage, with a one-time test on the confirmation samples. Damage found on L comes from two
  sources: print OCR errors, which fall from the 1950s to none in the 2020s, and extraction
  failures (markup stripped without spaces, titles and bylines run into the text), about 1% to 3%
  of usages in every decade.
- **The OCR check's test (2026-11-29)** passes: on the confirmation samples, which the cut never
  saw, the AUC is 0.942 and 0.942 inside decades, against bars of 0.75 and 0.70 (the first score:
  0.628). 115,071 drawn usages (10.9%) are OCR-heavy: 20.3% of the 1950s' and 6.6% of the 2020s'.
  About half of the flagged usages are damaged, and the cut finds 85% of the damaged ones. The
  text is not corrected; OCR-heavy usages are left out of the main measure, and both versions are
  reported.
- **Spent:** 30.88 dollars of the API's 36-dollar cap for the judges; the decision models ran on
  the runner (about 7 hours for the call, about 16 for the damage pass).

## Step 8: the gap report (4.8)

1. **`curated/comparisons.tsv`** (4.7), with `catalog/comparisons.py` (each target in the word
   table, valid fields and periods), approved by the author.
2. **The `params.yaml` section `report_gaps`:** floor 500 (provisional), caps by role (candidates
   300), and words sized by year (*attention* AI, *platform* communication, *alignment* AI).
3. **`usages/…count_usage_pools`:** each word's usage pool per field and year, summed per
   decade: its drawn usages in kept regular abstracts, less the junk gate's exclusions and the
   OCR-heavy usages, which are counted beside the pool.
   - The floor applies to these pools, not to abstracts in general. That is how the
     literature sets floors: 100 uses per period in SemEval-2020 and DWUG, at least 50 in
     Montariol et al. 2021. So 500 is generous.
   - The report adds each word's dispersion over abstracts (Gries 2008, DP) per cell.
4. **`fetch-word-totals`** (by hand): OpenAlex's count per cell under the floor, at 10 credits
   each, guarded by the daily budget, registered with `dvc add`.
5. **The `report_gaps` stage** (`review/gap_report.py`), writing `data/processed/gap_report.md` and
   `.parquet`. Held-out rows are sealed.
6. **`curated/download_plans/<date>.tsv`**, approved by the author. Then `download-abstracts
   --plan`, reusing `OpenAlexClient.download_cell`, registered with `dvc add`.
   `scripts/fetch_sense_words.py` is deleted.
7. **Downloaded cells as a second source** through stages 2–3: parts per word, the `source` column,
   skipped by the static view, one source per word in the usages. This is the heaviest piece and
   gets a short plan of its own when reached.
8. **Rerun stages 2–7** for the new abstracts, gate them again, and record the version of record
   for inference.

**Bar:**
- The plan covers only comparison cells under the floor.
- After the top-up, every planned cell is at or above the floor, or its shortfall is documented.
- The regular cells' kept works and removals change by <0.1% (`compare-corpus`).

**Decisions:**
- the comparisons;
- the floor and the caps;
- the 11 old downloads in `data/raw/openalex_words/` (register them, or download again under a
  plan). On 2026-11-28 the runner's copy moved out of the checkout, to
  `~/archive/interpretant-bazzite-2026-11-27/data/raw/openalex_words` (a second copy is on its
  HDD archive); the Mac keeps its own;
- a full rerun of the corpus-level rules (4.8) or applying the regular corpus's decisions to the
  downloads.

**Decided 2026-11-28** (the author), from a first count of the locked usages table after the junk
exclusions:
- **The comparisons** are `curated/comparisons.tsv`: the four documented changes and four stable
  checks of agenda 7.1, *embedding* in AI (second wave), and two exploratory comparisons from past
  rounds (*consciousness* in philosophy, *representation* in AI). *prompt*, *hallucination*,
  *transformer* and *cloud* hold 0 to 31 usages in their early periods; as arriving senses they go
  to the anachronism test (step 5), not to a comparison.
- **The held-out comparisons** go in `curated/held_out_comparisons.tsv`, tracked by DVC beside
  `curated/held_out.tsv`. A script drafts them from the held-out evidence: a change compares the
  decade before its arrival with the arrival decade (the rule of 50 the set was built on), in the
  evidence field with the largest usage pool in the smaller period; a stable word takes the
  adjacent decades and the evidence field with the largest pool in its smaller period. The
  author checks the words privately; outputs name them by their sealed names.
  *Corrected 2026-11-29:* this rule is not the rule of 50. That rule counts a word's abstracts
  over the whole corpus, in all the decades before its date and from it on (`docs/held_out.md`);
  the rule above is one field and two decades. The wide window below replaces it.
- **The floor stays 500** usages per comparison cell. The cells under it are mostly the
  documented changes' early periods (*attention* AI 2010s 328, *alignment* AI 2010s 102,
  *platform* communication 2000s 135), the same three words the yearly series downloads anyway.
- **n is 500** usages per period for every comparison, target and controls alike (6.3's cap). At
  1,000 J's chance level would halve, but every control needs n usages in both periods of a regular
  cell of at most about 10,000 abstracts: only 22 to 83 content words reach 1,000 abstracts in the
  cells counted (98 to 259 reach 500), before matching, so the rank test would often lack its 19
  controls. n stays a parameter (`report_gaps.n_per_period`).

**Decided 2026-11-29** (the author), for the downloads (items 6 to 8):
- **The regular decisions are frozen.** The regular corpus stays byte-identical: the word repairs
  and templates learned from the regular parts apply to the downloads, and near-duplicates check
  downloads against the regular works, never the reverse. This settles the open choice above (a
  full rerun or applying the regular corpus's decisions): a full rerun could shift regular texts,
  and any shift would undo step 7's frozen results (L's labelled usages, the scored gate, the
  damage scores). `compare-corpus` must show no change in a regular cell, stricter than the 0.1%
  bar.
- **The yearly words** (*attention* in AI, *platform* in communication, *alignment* in AI) are
  downloaded to a pool of 100 usages a year, over the years of their compared decades; thin years are
  pooled as experiment 3 allows. Every other downloaded cell aims at the floor.
- **The 11 old downloads stay archived and unregistered.** Every word is downloaded again under one
  procedure: the current filters, the work metadata in the same request, a seed and a manifest.
- ***component* and *having*** are downloaded. OpenAlex's stemmed search for *having* also returns
  *have* and *has*, so a trial measures its yield first; if a cell would need more than about
  10,000 works, the author decides.
- **Regular parts keep their usages of downloaded words**, so L's labels and the scored gate stay
  valid; one source per word applies when usages are counted and drawn for the measures.
- **Names.** A download part is `<field>_<decade>.<token>`, with source `download:<token>`; the
  token is the lemma, or `h-` and the sealed name's hex digits for a held-out word, so no name or
  path shows a held-out word.

**Decided 2026-11-29** (the author), after step 7 closed:
- **The floor counts the usage pool:** a cell's drawn usages in kept regular abstracts, less
  the junk exclusions and the OCR-heavy usages, since the main measure leaves out both (step 7's
  remedies). The OCR-heavy usages are counted beside the pool, for the version of the measures
  reported with them. The count first planned ("usable usages") kept the OCR-heavy usages in,
  so a cell at the floor could give the main measure fewer than n usages: about 20% of the
  1950s' usages are OCR-heavy. More cells fall under the floor, mostly in early decades, and the
  top-up grows with them.

**The first count (2026-11-29)** (`count_usage_pools`, `2e5d4f7`; OpenAlex's word totals,
`4bc15db`): the pools hold 928,249 usages, with 106,024 OCR-heavy usages beside them.
- **Development.** 13 of the 22 comparison cells are under 500. OpenAlex holds at least 598 works
  for each, so downloads can fill them; *platform* in communication in the 2000s is the tightest
  (598 works for a pool of 124).
- **Held-out, by the first draft rule.** 21 of the 24 changes hold fewer than 50 usages in a
  period, and 42 of their 48 cells have fewer than 500 matching works in all of OpenAlex, often 1
  to 60. No download fills those cells: before a sense arrives in a field, the word is rare there.

**Decided 2026-11-29** (the author), from that count: the held-out comparisons use a wide window.
- **A held-out change** compares all the corpus's decades before its arrival decade with the
  arrival decade onward, over all the corpus's fields: the periods the set was selected on. By
  sealed name, the changes with at least this many pooled usages on both sides:

  | Both sides hold at least | First draft rule | Evidence fields, all decades | All fields, all decades |
  |---|---|---|---|
  | 50 | 3 | 6 | 21 |
  | 100 | 2 | 5 | 12 |
  | 200 | 0 | 2 | 6 |

- **Each comparison carries its n,** the usages drawn per period, as a column of the comparisons
  table (agenda 4.7): the smaller side's pool, at most 500 (`report_gaps.n_per_period`) and at
  least the floor. The held-out floor is 50 (`report_gaps.held_out_floor`), the set's own rule;
  the development floor stays 500. The rank test stays valid at any n, since a comparison's
  controls are drawn at its n (agenda 6.3); a small n lowers its power. The 21 measurable changes'
  smaller sides run from 52 to 635 usages.
- **Each stable word mirrors a change:** it takes one measurable change's two periods and its n
  (or its own smaller side, if lower), so both groups are measured the same way. The measurable
  changes are sorted by arrival decade and sealed name, the stable words by
  `sha256("20261413:<sealed name>")`, and the i-th stable word takes the change at position i
  modulo the number of measurable changes. Every stable word holds at least 52 usages on both
  sides of every split decade from 1970 to 2010.
- **Three changes** hold 11, 15 and 34 usages before their arrival. They stay in the table,
  flagged, and are not measurable unless a download lifts them.
- **Controls** (for step 5 and the confirmation plan): a comparison over several cells draws each
  control with the same field and decade mix as the target's sample, so a shift in that mix is not
  read as a change of meaning.
- **Downloads for held-out words** are decided after the new gap report. One source per word would
  mean downloading a held-out word in up to 88 cells. `fetch-word-totals` asks only about sides of
  one cell, the development comparisons.

**The gap report (2026-11-29)** (`report_gaps`, `b5b25be`; `metrics/gap_report.json`; the held-out
comparisons redrafted and registered, `b397546`): 57 comparisons, and 16 of their 114 periods are
short of n.
- **Development:** 13 of the 22 periods are short of 500, in 9 of the 11 comparisons. Only
  *network* and *representation* in AI are full.
- **Held-out changes:** 21 of the 24 are measurable, at an n from 52 to 500 with a median of 109
  (12 at 100 or more, 6 at 200 or more). Three are short of the floor before their arrival, with
  pools of 34, 15 and 11 (`held-out:2c676bb34422`, `held-out:5ff5c82d203d`,
  `held-out:779d6b6eedf0`).
- **Held-out stable words:** all 22 are measurable, at the n of the change each mirrors (52 to
  500; two take their own smaller pool, 152 and 91). With 22 stable words and 21 measurable
  changes, one change is mirrored twice.
- **The first draft's word totals** (82 held-out cells, keyed by that draft's ids) stay in
  `data/raw/word_totals` as its record; the report reads only the development cells' totals.

**Corrected 2026-11-29** (`764a43b`; the count and the report run again, `550a6ec`, `ea1cb86`):
the pools counted a work sampled for several fields under its first field alone, so fields later
in the alphabet were undercounted. A work now counts in every field it lists, and once in the rows
over all fields, which the held-out comparisons add up. About 4% of the kept works list several
fields.
- *attention* in psychology holds 514 and 582 pooled usages in the 2010s and 2020s, not 424 and
  506, so that comparison is full. The other 20 development periods are unchanged.
- 15 of the 114 periods are short of n, not 16: 12 development periods in 8 comparisons, and the
  three held-out changes.
- The held-out comparisons are unchanged: their pools already counted each work once, and the
  redraft is byte-identical. *attention* is still downloaded, for its AI cells.

**The download trial (2026-11-29)** (`scripts/evidence/download_trial.py`, `edaa91a`): 200 works
per word in one cell each, 14 requests, kept outside the corpus. The yield is pooled usages per
downloaded work: the share of the downloaded works whose abstract holds the word's form (OpenAlex's
search is stemmed), times the share of the regular cell's works with the form that give a usage to
the pool.

| Word and cell | OpenAlex total | With the form | Pooled share | Yield | Works for a pool of 500 |
|---|---|---|---|---|---|
| *attention*, AI 2010s | 13,594 | 98.5% | 91.2% | 0.90 | 696 |
| *alignment*, AI 2010s | 4,388 | 100% | 93.4% | 0.93 | 670 |
| *platform*, communication 2000s | 598 | 100% | 84.9% | 0.85 | 598 (every work) |
| *embedding*, AI 2010s | 12,782 | 64.0% | 92.7% | 0.59 | 1,053 |
| *component*, AI 2010s | 18,557 | 100% | 91.5% | 0.92 | 683 |
| *having*, AI 2010s | 102,638 | 10.0% | 87.2% | 0.09 | 7,169 |
| *consciousness*, philosophy 2010s | 9,987 | 99.0% | 85.6% | 0.85 | 738 |

- **The works needed** carry the 25% margin. The shares come from 200 works and from one cell per
  word, so they are estimates; the 2020s cells were not trialled.
- ***having*** stays: 7,169 works a cell is under the limit of about 10,000 the author set. Nine of
  ten works OpenAlex returns hold only *have* or *has*.
- ***platform*** in communication in the 2000s can reach a pool of about 508 with every matching
  work, and so cannot reach 100 usages a year; its thin years are pooled (experiment 3).
- **Copies of regular works.** 78 of the 1,400 trial works are already in their regular cell (46
  of *platform*'s 200), and 12 of the 78 differ in text from the regular row: OpenAlex has changed
  those records since the regular sample. A copy that differs is scored on its own text in step
  7's top-up.

**The download (2026-11-29)** (the plan `curated/download_plans/2026-11-29.tsv`, approved by the
author, `11b4ded`; the trees registered, `796fe6c`): seven development words in the 18 cells of
their comparisons, 29,914 works with their OpenAlex metadata, in 6 minutes, seed 20261412.
*attention*, *alignment* and *platform* are sampled by year in their field (a pool of 100 a year),
the others by decade (a pool of 500); a sample is the target divided by the trial's yield, with the
25% margin. Every sampled period received what it asked for.
- **Thin periods are taken whole:** 8 of the 10 years of *attention* in AI in the 1990s (1,108 of
  OpenAlex's 1,117 works), and 9 of the 10 years of *platform* in communication in the 2000s (577
  of 598).
- ***platform* in communication in the 2000s** first missed 21 works: one year holds 169 and was
  sampled at the plan's 148 a year. The cell needs every work, so the plan's row was amended to 200
  a year (`de9b380`), the cell's two files were removed and the plan was run again: it now holds
  all 598 works, and the trees hold 29,935 (registered again). At the trial's yield the cell
  reaches a pool of about 508.
- **The plan's manifest** now keeps the cells its earlier runs wrote (`6eed877`); before, a second
  run of a plan would have recorded only its own cells.
- **Linked sources** for the downloaded works (`fetch-linked-sources`, 2026-11-29; the trees
  `data/raw/crossref_downloads` and `data/raw/pubmed_downloads`, registered): Crossref holds 22,752
  of the 24,650 works with a DOI, and PubMed 1,681 of the 1,682 with a PubMed id. The regular
  cells' records were complete, so the run asked nothing about them and left their trees as
  registered.

**The downloads through the corpus stages (2026-11-29)** (the stages run one at a time with
`dvc repro --single-item`, from the staging tables to the sentence view; the usages with
`build-usages --resume`, which keeps the regular parts the transformer wrote, then `dvc commit`;
the last record is `1282a27`).
- **The regular samples are unchanged.** Checksums of the 795 regular stage files were taken before
  the run. After it, 708 are byte-identical: the three decision tables and every regular part of
  the repaired texts, sentences, sentence languages, annotated abstracts, static view, abstracts
  table, sentence view and usages. The other 87 are files of the spaCy document cache, which is
  written again on every pass and is not in the DVC store; the stages that read it gave identical
  outputs.
- **The corpus rules keep 29,709 of the 29,935 downloaded abstracts (99.2%).** They drop 140
  near-duplicates, 40 web scrapes, 26 texts not in English and 20 others. A search for a word
  returns works whose abstract holds it, so few are empty or not abstracts.
- **The usages:** 24,073 of the downloaded words, 15,252 drawn, before the junk gate's top-up and
  the damage detector read them.

  | Word | Cell | Works | Drawn usages |
  |---|---|---|---|
  | *attention* | AI 1990s, 2000s, 2010s, 2020s | 1,108, 1,400, 1,400, 984 | 1,020, 1,347, 1,373, 962 |
  | *attention* | psychology 2010s, 2020s | 696, 696 | 632, 662 |
  | *alignment* | AI 2010s, 2020s | 1,340, 947 | 1,310, 938 |
  | *platform* | communication 2000s, 2010s | 598, 1,480 | 570, 1,425 |
  | *embedding* | AI 2010s, 2020s | 1,053, 1,053 | 642, 789 |
  | *component* | AI 2010s, 2020s | 683, 683 | 673, 680 |
  | *having* | AI 2010s, 2020s | 7,169, 7,169 | 474, 330 |
  | *consciousness* | philosophy 2010s, 2020s | 738, 738 | 711, 714 |

- ***having* is short in both cells** before any exclusion: 474 and 330 drawn usages. The trial's
  share of works holding the form, 10.0% of 200 works in the 2010s, was too high: the download
  gives 6.6% in the 2010s and 4.6% in the 2020s, which was not trialled. A pool of 500 would need
  about 9,000 works in the 2010s and about 12,500 in the 2020s, over the limit of 10,000 at which
  the author decides.
- ***platform* in communication in the 2000s** holds 570 drawn usages from every work OpenAlex
  holds; whether its pool reaches 500 depends on the exclusions.

**Decided 2026-11-29** (the author), after the downloads went through the corpus stages:
***having* is dropped as a comparison.** A pool of 500 would need about 9,000 and 12,500 works in
its two cells; nineteen of twenty works OpenAlex returns for it hold only *have* or *has*. It was
the only verb among the comparisons, and *component* is the same kind of check, a general word in
AI from the 2010s to the 2020s. The stable checks are now three comparisons: *attention* in AI
from the 1990s to the 2000s and in psychology from the 2010s to the 2020s, and *component*. The
word stays in the word table with its regular usages. Its two download cells (14,338 works) and
their records are removed, its rows leave the download plan, and the corpus stages are run again.

**The corpus stages without *having* (2026-11-29)** (the downloads registered again, `e072da3`;
the last record is `beb9657`): 16 download parts of six words hold 15,597 abstracts. The corpus
rules keep 15,447 (99.0%), dropping 104 near-duplicates, 26 texts not in English and 20 others.
They give 23,201 usages of the downloaded words, 14,448 drawn: the table above without its
*having* row. Each part's usages were checked against the texts of its kept abstracts. The regular
samples' 708 stage files outside the document cache are byte-identical to the snapshot again.

**Decided 2026-11-29** (the author, on Claude's recommendation), after the gap report:
- **No second private check of the held-out comparisons.** The author's review of 2026-11-19
  judged every held-out word with its sources (`docs/held_out.md`). The redraft adds no judgement:
  each comparison's periods follow from the arrival decade of that evidence, with no choice of
  field, and its rule was checked on the runner by sealed name and count (46 comparisons, the
  periods split at each arrival, n between 50 and 500).
- **No downloads for held-out words for now.** The corpus is frozen with 21 of the 24 changes
  measurable. A download would cover up to 88 cells a word and its text would pass step 7's
  top-up, and it helps only where OpenAlex holds more than the regular sample: inside single
  fields, 42 of the first draft's 48 change cells held fewer than 500 matching works; across all
  fields this is not measured. The confirmation plan estimates the test's power before any
  held-out word is measured; if the set is too weak then, the words are downloaded by the same
  procedure. Until then the three changes under the floor are not measurable.

**Step 7 on the downloads (2026-11-29).** The gate's rules for a top-up are applied by its
amendment of the same day (`docs/junk_gate.md`, `8977e82`), committed before any downloaded record
is scored or judged. In the code:
- `score_records` and `score_usage_damage` read the regular samples' parts first, so they score
  only what the downloads add: 13,351 of the 14,023 records behind the downloads' drawn usages,
  and the usages no regular part holds. The damage detector's metrics count the downloads apart.
- `build_junk_gate` builds the regular samples' tables and metrics from the regular parts alone.
  It writes the downloads' records with their calls and the downloads' cells in two more tables,
  and a `downloads` section in the metrics.
- `draw-junk-gate --set topup` draws the 300 usages and the flagged cells' samples as one set, and
  `score_junk_gate.py topup` scores it once: the bar, the cells and the top-up's exclusions.

**Step 7 on the downloads: the runs before the judges (2026-11-29)** (the last record is
`c94e280`):
- **The call.** The two decision models scored the 13,351 new records; 129 reached the screening
  model's lowest cut-off and went to the confirming model. 67 of the 14,023 download records are
  called junk (0.5%): 59 new ones and 8 that are also regular records. They hold 67 drawn usages.
- **The screen.** None of the 14 download cells is flagged, so no confirmation sample is drawn.
  The cells hold 0 to 13 usages from records called junk, at or below what their decade's regular
  rate gives.
- **The damage detector** scored the 13,792 usages only the downloads hold. 1,085 are OCR-heavy
  (7.9%: 11.5% of the 1990s', 5.5% of the 2020s'), against 10.9% of the regular samples' usages.
- **The regular results are unchanged.** The gate's three regular tables are byte-identical to
  the snapshot taken before the runs, the regular rows of the damage scores are identical, the
  metrics' regular sections are identical, and `metrics/corpus.json` did not change.
- **The top-up's draw** (`f61604f`): the 300 usages, none already labelled, from all 14 cells.

**One source per word, in the counts (2026-11-29).** `count_usage_pools` counts a word with a
download part in its download alone, and every other word in the regular samples. So a downloaded
word's usages in the regular samples are left out of its pool, and its pool exists only in the
cells it was downloaded for. The exclusions it reads are the gate's and every top-up's, and it
refuses to count a download before a top-up has written its exclusions. Each pool row and each
line of the gap report names its source.

**The top-up's result (2026-11-29)** (`docs/junk_gate.md`, "The top-up for step 8's downloads";
`61d4391`). The top-up passes. The judges call all 300 sampled records abstracts, and the gate's
call clears 299 of them (bar 97%). No download cell is flagged. 67 usages of the downloads are
excluded. The judging cost 0.59 dollars.

**The pools per source and the final gap report (2026-11-29)** (`count_usage_pools`, `36cfdef`;
`report_gaps`, `3d1f5f0`). The pools hold 876,669 usages, with 99,619 OCR-heavy usages beside
them. 3 of the 112 comparison periods are short of n, all three of them held-out changes.
- **Development: every period is at or above 500.**

  | Comparison | Source | Early pool | Late pool |
  |---|---|---|---|
  | attention-ai-2010 | download | 1,260 | 922 |
  | alignment-ai-2010 | download | 1,215 | 902 |
  | network-ai-1980 | regular | 1,098 | 2,208 |
  | platform-communication-2000 | download | 508 | 1,292 |
  | embedding-ai-2010 | download | 613 | 755 |
  | attention-ai-1990 | download | 889 | 1,217 |
  | attention-psychology-2010 | download | 533 | 597 |
  | component-ai-2010 | download | 632 | 656 |
  | consciousness-philosophy-2010 | download | 621 | 640 |
  | representation-ai-1980 | regular | 1,020 | 672 |

  The closest is *platform* in communication in the 2000s, at 508 from every work OpenAlex holds.
- **Held-out: 21 of the 24 changes and all 22 stable words are at or above their n.** The three
  changes under the floor are not measurable, as decided above.
- **The yearly words** aim at 100 usages a year. Every year reaches it except the years where
  OpenAlex holds too few works, and there every work was taken:
  - *attention* in AI: 57 to 95 a year in 1990 to 1995 and in 1997 (77 to 115 works a year);
    106 or more from 2000.
  - *platform* in communication: 9 to 67 a year in 2000 to 2007 (15 to 78 works a year); 117 or
    more from 2008.
  - *alignment* in AI: 116 or more in every year.
  - A few works dated 2027 give 4 and 9 usages.

  Experiment 3 pools its thin years, as planned.

**Step 8's bar (2026-11-29).** Every planned cell is at or above the floor, or its shortfall is
documented above: the three held-out changes, and the yearly words' thin years. The regular cells
are unchanged: the regular samples' stage files are byte-identical through the corpus stages, the
gate's regular tables are byte-identical, and `metrics/corpus.json` did not change when
`report_corpus` ran again (`c94e280`).

**Step 8 closed (2026-11-29)** (the author). **The version of record for inference is the lock at
`712dc0e`.** It holds:
- the corpus tables, with the regular samples unchanged and the six words' downloads beside them;
- the usages table: 1,055,201 drawn usages of the regular samples and 14,448 of the downloads;
- the junk gate's exclusions (20,928 usages of the regular samples, 67 of the downloads) and the
  damage scores (116,156 of 1,068,993 usages are OCR-heavy);
- the usage pools (876,669 usages), counted from each word's one source;
- the comparisons: 10 development ones, each with at least 500 usages in both periods, and 46
  held-out ones, of which three changes are not measurable.

`dvc status` reports every stage up to date. Ten stages were recorded with `dvc commit`, without a
rerun (`build_linked_tables`, `count_word_repairs`, `annotate_corpus`, `detect_languages`,
`clean_corpus`, `build_corpus`, `build_static_view`, `build_sentence_view`, `build_usages`,
`build_junk_gate`). Since their last run, the only change in what they depend on was in shared
modules they do not use: three new catalog entries, a helper that sorts part names, and the reader
of the exclusions.

Left open, each for a deliberate decision later: downloads for held-out words (at the
confirmation plan's power estimate), and the author's possible check of the gate's call
(`docs/junk_gate.md`, the note of 2026-11-28).

## Order, gates and runtimes

0 → 1 → 2 → 3 → 4 → 5 → 6 → 7's pre-registration → 6's full run → 7's gate → 8.

- The held-out words are fixed before step 6.
- Step 6's code can be written while step 3's audit runs. Its full run needs step 4 (each usage
  records the static token).

**Runtimes on the remote runner (estimates):**

| Run | Time |
|---|---|
| Step 1 draft | 5 min |
| Step 2 spelling table | 3–5 min |
| Step 3 compound builder and audit items | 2–4 min each |
| Step 4 build and check | 5–9 min |
| Step 5 sentence view | 1–2 min |
| Step 6, small model | 6–10 min |
| Step 6, model comparison | 5 min (GPU) |
| Step 6, transformer, full run | 1–1.5 h (GPU; cache annotations by sentence hash if chosen) |
| Step 8 report | <2 min |
| Step 8 rerun after a top-up | 25–40 min |

## For the inference phase (noted here, not in scope)

- **A shuffled-decade control:** a claimed effect must vanish on a corpus with its time labels
  shuffled (Dubossarsky et al. 2017).
- **Feed raw, cased sentences to XL-LEXEME** (Kutuzov and Giulianelli 2020; Kutuzov et al. 2022),
  with an ablation that replaces only the target with its spelled lemma, since the target's surface
  form biases contextual vectors (Laicher et al. 2021).
- **A small test of sentence against abstract context** (Martinc et al. 2020 raise it, untested).
- **Document-level bootstrap intervals** (Lijffijt et al. 2016).
- **The junk gate's checks** (`docs/junk_gate.md`, "The checks left for inference"), before any
  target's drift is read: whether J moves when capitalised targets, modifier and compound roles,
  list-like sentences, mentions, short sentences, OCR-heavy usages or predicted junk are removed,
  each against the same number of usages removed at random, and what each outcome does.

## Verification

- **Each step:** the gates on every commit; new unit tests per module (named above); end-to-end
  pipeline tests on the synthetic corpus (`tests/corpus_catalog.py`); `tests/test_dvc_stages.py`
  for every new stage's dependencies.
- **Data:** each step's pre-registered bar, run on the remote runner, with its results appended to the
  step's doc. `dvc status` clean after each lock commit, and `git diff --stat` empty on the three
  fingerprint modules before each run.
- **Invariants carried through:**
  - no target mapped away (exceptions, spellings and compounds);
  - static views aligned with R_B;
  - draws independent of other abstracts;
  - matching refuses documents without entity annotation;
  - held-out words never printed.
