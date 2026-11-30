# The junk gate (phase step 7; decision agenda 4b)

*The pre-registration, committed on 2026-11-27, before step 6's locked `build_usages` run and
before any record of the gate's population is judged. The text above "Results" is not edited
after that; a change made before the data is read goes in as a dated amendment, in its own commit.*

## What the gate asks

How much of each target word's drawn usages, per decade, comes from text that is not the work's
own prose (junk)? The main measure, J, reads the corpus only through drawn usages, so junk reaches
it only there. Junk that differs between the periods of a comparison can look like semantic change.

- **Why per decade.** A 2026 study of OpenAlex abstracts (Kim, Holst and Ginis) rejects about 21%
  of abstracts before 2000, about 12% for 2000–2019 and about 6% for 2020–2025.
- **Why per word.** Matched controls absorb junk that a whole decade shares. They can't absorb one
  word's own excess.
- **How large an excess matters.** J is half the squared distance between the two periods' mean
  vectors (agenda 6.3). If the periods' junk shares differ by d and nothing else differs, J equals
  d² times the J between junk and real uses: 1% of it at 10 points, 4% at 20 points.

## What was read before this was written

- **Counts on the working usages table** (the table before the locked run), with no word printed:
  99 words, 788 word-by-decade cells, 1,055,201 drawn usages from 445,687 records. The median cell
  has 471 drawn usages; 613 cells have 100 or more and 71 have under 30.
- **Non-LLM signals there:** records with no finite verb are 0.55% of those records;
  repository-only records are 8–15% of drawn usages per decade; list-like sentences about 1%.
- **Run 3's 200 record verdicts** (`data/review/run3/verdicts.jsonl`) and the earlier reviews'
  figures (agenda 4b): 30 non-abstracts and 3 unsure of 200 in run 3; 16 failures of 200 in the
  provisional check after the cleaning batch.
- **Not read:** any junk label on the gate's population, and any drift.

## The decisions behind the design (the author, 2026-11-27)

1. Checks that need J are fixed here and run at the start of inference, before any target's drift
   is read. Nothing encodes the usages table yet, and the phase ends before encoding.
2. A trained classifier scores every record. Judges are not used at scale: judging 32,000 to 44,000
   records was priced and set aside.
3. The Claude judges label through the API (`judge-api`).
4. A failing cell keeps its place in the comparisons; its junk is left out.
5. The judges are calibrated on run 3's 200 records, on the author's second look at the disputed
   ones, and on 30 fresh records the author judges blind.
6. Local models are trialled as judges, as a comparison. The trial changes no verdict of the gate.

## Definitions

- **A record** is a kept work's abstract. Its text here is the text outside removed ranges
  (`corpus/removals.kept_text`), which is what the measures read.
- **A drawn usage** is the one usage drawn per work and word (`usages/usage_selection.py`).
- **A cell** is a word and a decade, over all fields.
- **The codebook** is `curated/judging/junk_gate/prompt.md`. It follows agenda 4b's failure
  definition: junk is text that is not the work's own prose. Article openings, book reviews,
  editorials and comments count as abstracts. Its categories draw on Kim, Holst and Ginis's.
- **An answer** has a note, a verdict (`abstract`, `mixed` or `junk`), the kind of junk, whether
  the marked sentence is the work's own prose (`own`, `other`, `none`), and whether it is damaged.
- **A junk usage** is a drawn usage whose record's verdict is `junk` or whose sentence is `other`.
  The measure reads one sentence per usage, so a real abstract's stray citation line counts.
- **A junk record** is a record whose verdict is `junk`. The classifier learns this.

## The items

- **The text shown** is the record's kept text. Up to 6,000 characters are shown whole. A longer
  text shows its first 3,500 and last 1,500 characters, and the marked sentence with 300
  characters on each side if it falls between; `[… cut …]` marks each gap.
- **The marked sentence** is the drawn usage's sentence, between ⟦ and ⟧. No word is shown, and
  the item carries no field, decade, source or year.
- **Order.** Items are shuffled with seed 20261405 and numbered in that order.
- Items quote corpus text. They stay where they are drawn, out of git; the key holds work ids and,
  for words, `Word.reported_name`.

## The sets

Each draw takes the smallest values of `sha256(seed:work:word:content_key)`
(`usages/identifiers.build_draw_key`), so it never depends on row order or on other records.

- **L, the labelled sample: 4,000 usages.** In each decade, the 500 drawn usages with the smallest
  keys under seed 20261401, over all words and fields. L is drawn by usage, so its junk share
  estimates the share of the decade's drawn usages that are junk.
- **E, the enrichment set: 600 records,** seed 20261402, from records likely to be junk. A record
  already in L is skipped.
  - 200 whose text has no finite verb outside removed ranges (the static view's `finite_verbs`);
  - 200 with a drawn usage in a list-like sentence (`usages/traits.py`);
  - 200 flagged `repository_only` whose kept text is under 500 characters.

  E is used to train the classifier and for nothing else.
- **Run 3: 200 records,** with the text they had in run 3. The author judged them on 2026-11-14,
  with the removed ranges highlighted and the field and decade shown. Cleaning has changed some
  texts since, so the judges see run 3's own kept text. No sentence is marked.
- **The confirmation samples: 40 usages per flagged cell,** seed 20261404 (below).

## The Claude judges

- **Who.** Two `claude-sonnet-5-5` judges label every item on their own. A `claude-opus-5-5`
  adjudicator settles the items where one says `junk` or sentence `other` and the other does not.
  On other differences the first judge's answer stands.
- **How.** `judge-api`: the Message Batches API at high effort with adaptive thinking, one item
  per request, the codebook as the whole system prompt, the answer constrained to its schema.
- **The budget.** At most 60 US dollars in all. If the confirmation samples would pass it, the
  judging stops and the author decides.

## The calibration, in three steps

**Step 1: run 3.** The judges label run 3's 200 records. Against the author's verdicts, with r018
counted as junk (the author's decision of 2026-11-15) and the 3 unsure records left out, all three
bars must hold:

| Bar | Passes when the judges are good | Passes when they are not |
|---|---|---|
| At least 178 of 197 agree | 99.8% of the time at a true 95% | 1.8% at 85% |
| At least 27 of the author's 31 junk are found | 98.2% at 95% found | 8.3% at 75% found |
| At most 6 of the 166 abstracts are called junk | 95.0% at a 2% false-junk rate | 5.0% at 7% |

Agreement alone can't see missed junk: judges that find half of it and raise no false alarm agree
on 92%. `mixed` counts as an abstract here, since run 3 was judged by record.

**Step 2: the second look.** The author looks again at the records where the judges' final verdict
differs from theirs, on a page that shows the text and no verdict. The answers are saved
(`data/review/junk_gate/run3_second_look.json`). They stand in for the corrections of 2026-11-16,
which were never saved by record. The bars of step 1 use the first verdicts; the second look gives
the reference for the judges' error rates below.

**Step 3: the fresh 30.** After L and E are judged, the author judges 30 of their records blind,
drawn with seed 20261403: 12 of L's that the judges call junk, 8 of L's that they call abstracts,
and 10 of E's that they call abstracts (where missed junk would gather). The judges are accepted
at 27 or more of 30. Judges agreeing 95% of the time reach that in 94% of draws, at 80% in 12%.

- **What each step can show.** Run 3 shaped the codebook, so it is a development set, and the
  fresh 30 are the only blind test. At 30 they are a weak test of missed junk; the second bar of
  step 1 carries that evidence.
- **If a bar fails.** The codebook is revised once and the step is repeated. For step 1 that is
  before L and E are judged. For step 3 a new 30 is drawn (seed 20261409), and every label made
  under the old codebook is judged again. A second failure goes to the author.

## The decade rule

It reads L alone, with no classifier.

- **The bar.** A decade passes with at most 52 junk usages in its 500. It passes 97.7% of the time
  at 8% junk and 65% at 10%, and fails 95.5% of the time at 13%. Eight decades at 8% all pass 83%
  of the time.
- **The comparison.** Each decade's junk count is tested against the other seven decades together
  (Fisher's exact test, one-sided, at 0.05/8). This is the pattern the gate exists to catch.
- **If any decade fails either.** Every drawn usage from a record the classifier calls junk goes
  into the exclusions table, in every decade, and the measures are reported with and without it.
  The exclusion covers all decades so that both sides of a comparison are treated alike.
- **Also reported:** each decade's share with its Wilson interval, and the share corrected for the
  judges' error (Rogan and Gladen 1978) from their sensitivity and specificity against the
  author's second-look verdicts (posterior draws with seed 20261407, as in the usages audit). The
  correction is a check, not part of the bar.

## The classifier

- **The vectors.** Each record's kept text is encoded by `BAAI/bge-base-en-v1.5` at revision
  `a5beb1e3e68b9ab74eb54cfd186867f64f240e1a`: the first 512 tokens, the vector of the first token,
  normalised to length 1 (768 numbers). The model is not trained further.
- **The surface features.** The encoder lowercases its input, and capitals are the main sign of
  lists and titles. So 13 features of the kept text are added, each standardised on the training
  records:
  1. the logarithm of its length in characters;
  2. the logarithm of its number of words;
  3. the logarithm of its number of sentences;
  4. the share of its words that start with a capital;
  5. the share of its words written all in capitals;
  6. the share of its characters that are digits;
  7. the share of its characters that are punctuation;
  8. its list separators (`.-`) per 100 words;
  9. whether it has a finite verb outside removed ranges;
  10. the share of its lower-case words that are unknown (the OCR score below, on the whole text);
  11. the share of the record's characters that cleaning removed;
  12. whether it ends with a full stop, question mark or exclamation mark;
  13. the mean number of words per sentence.
- **Never a feature:** the decade, year, field, source or word.
- **The model.** Logistic regression (scikit-learn's `LogisticRegression`, C = 1, balanced class
  weights, the default solver), trained on the junk records of L and E against the rest.
  Nothing is tuned.
- **Cross-fitting.** L's records are split in 5 folds by the hash of the work's source (its
  ISSN-L, or its source name, or the work itself when it has neither), so one journal's template
  never sits on both sides. Each fold is scored by a model trained on the other four and on E.
- **The cut-off.** Inside each training set, an inner cross-fitting of the same kind scores its L
  records, and the cut-off is the lowest score that still clears 97% of the abstracts there. It is
  applied to the held-out fold. The final model is trained on all of L and E, with its cut-off set
  the same way.
- **The quality bar.** On L's held-out verdicts, against the judges' junk records: sensitivity of
  at least 0.70 and specificity of at least 0.97, as point estimates. With about 200 junk records
  the sensitivity's interval is about 7 points either side.
- **If the bar fails.** The decision model's junk probability from the local trial takes the
  classifier's place if, with its cut-off set by the same rule, it meets the bar. Otherwise the
  author decides.
- **Reported:** the false-alarm rate by decade and by field, and for each decade the mean
  difference on L between the judges' label and the classifier's, with its interval. That
  difference is the classifier's bias in the decade (the correction term of prediction-powered
  inference, Angelopoulos et al. 2023).

## The cell rule: the classifier screens, the judges confirm

- **Why the classifier does not decide alone.** Correcting a cell's share for the classifier's
  error assumes it errs equally in every cell. It does not: the kinds of junk differ, and early or
  humanities abstracts look more like junk. A clean cell where the classifier's false-alarm rate
  is 10% instead of 3% would fail about 4 times in 10.
- **The screen.** For each cell with at least 100 drawn usages, take x, the number of its drawn
  usages from records the classifier calls junk, and q, that share over the whole decade. The cell
  is flagged when a count of x or more has a probability under 0.01 in a binomial draw of the
  cell's size at rate q.
  - With a classifier at the quality bar and a decade at 6% junk, a cell at 25% junk is flagged
    91% of the time at 100 usages and almost always from 200; a cell at 20%, 69% and 97%.
- **The confirmation.** For each flagged cell the Claude judges label its 40 drawn usages with the
  smallest keys under seed 20261404; a usage already labelled keeps its label. The cell fails at 9
  or more junk usages.
  - A cell fails 0.4% of the time at 8% junk, 7% at 13%, 41% at 20%, 70% at 25% and 89% at 30%.
- **The remedy.** When a cell fails, every drawn usage of that word from a record the classifier
  calls junk goes into the exclusions table, in all the word's decades. The cell stays in its
  comparisons, and each comparison of the word is reported with and without the exclusion.
- **Why the whole word.** At the quality bar about a third of what the classifier removes is real
  abstracts, of kinds that look like junk. Cleaning one cell and not the one it is compared with
  could itself look like change.
- **Cells under 100 drawn usages** are reported with their classifier share and its interval, not
  gated. Step 8's top-ups add to them, and the gate runs again then.
- **The exclusions table** holds a work and a word per row. The measures leave those usages out.
  The usages table of step 6 is not changed.

## OCR damage and the flags

No OCR correction was made before this step (the author, 2026-11-18). The gate scores damage and
leaves the question of its effect to the checks below.

- **The score.** For each drawn usage's sentence: the share of its lower-case words of 3 or more
  letters, the target left out, that are unknown. A word is known if
  `corpus/dictionary.is_dictionary_word` knows it, or if it appears in the kept text of at least 20
  kept works, so that technical terms do not count as damage. A sentence with fewer than 5 such
  words has no score. A dictionary share is the usual estimate of OCR quality without a reference
  text (van Strien et al. 2020).
- **Its check.** On L, the score must separate the sentences the judges marked `damaged` from the
  rest, with an area under the ROC curve of at least 0.75. If it does not, it is revised once,
  before any drift is read. If it still does not, the OCR check below is reported as not testable.
- **OCR-heavy usages** are those at or above the score that best separates the two groups on L
  (the largest sensitivity plus specificity).
- **The flag report,** from the locked table, per decade and per cell: the exact shares of
  capitalised targets, mentions, list-like sentences, modifier and compound roles, and sentences
  under 10 words.

## The checks left for inference

They need J, so they run when the usages are encoded, before any target's drift is read. Their
results are ratios over all words, with held-out words under their sealed names.

- **The subsets:** capitalised targets; modifier and compound roles; list-like sentences; mentions;
  sentences under 10 words; OCR-heavy usages; usages from records the classifier calls junk.
- **The test,** in the form of rounds S1 and S1b (`docs/predictions_cleaning.md`). For each
  comparison of `curated/comparisons.tsv` where the subset holds at least 10 usages of a cell:
  - D(subset) is the absolute change in J when the subset is removed;
  - D(random) is the mean absolute change over 100 draws (seed 20261406) that remove the same
    number of usages from each cell at random.

  The subset **moves J** when both hold: the mean D(subset) is at least 1.5 times the mean
  D(random), and it is at least half the mean bootstrap standard error of J (the document-level
  bootstrap). The second condition keeps a ratio of two tiny numbers from passing.
- **What each outcome does:**
  - **capitalised targets** move J: the name classifier of `docs/usages_audit.md` is trained on
    about 1,000 judged capitalised uses. Otherwise the names stay as they are;
  - **roles:** the measures are reported with and without modifiers and compound parts either way,
    as step 6 requires;
  - **list-like sentences, mentions, short sentences:** a subset that moves J is left out of the
    main measure, and both versions are reported;
  - **OCR-heavy usages** move J: OCR correction is considered (the author). Otherwise there is
    none;
  - **predicted junk** moves J: the usages of every record the classifier calls junk are left out
    of the main measure, in every cell.

## The local trial

A comparison, set before any local model has judged a record. It changes no verdict of the gate.

- **The question.** Can models that run on our own machines do the judges' work, and at what cost
  in time? Rao and Callison-Burch (2026) found that decision models can often stand in for LLM
  judges, and that both tend to err on the same items.
- **The job.** `judge-ollama` sends the same items and the same codebook to an Ollama server.
  - **Chat models** answer through `/api/chat` with the answer's schema, thinking off, temperature
    0 and seed 20261408.
  - **Decision models** answer through `/v1/systemone`, which returns probabilities and no text.
    They get three questions about the item: whether the text is the work's own prose (yes or no,
    with the codebook's definitions as criteria), the kind of junk (a choice), and whether the
    marked sentence is the work's own prose (yes or no). The record is junk at a probability under
    0.5 for the first.
- **The setups.** A setup is a model, its precision and its machine.
  - On the runner's graphics card (12 GB): `qwen3.5:9b` at 4 bits and at 8 bits, `gemma4:12b`,
    `bonsai-2:27b` and the decision model `pplx-decider-flash:4b`.
  - On the runner, partly in system memory: `gemma4:26b` and the decision model `d3:9b`.
  - On a second machine with 24 GB of shared memory, serving the runner over the private network:
    `gemma4:26b` and `qwen3.8:27b`. Records pass through its memory only; none is stored there.
- **Stage 1: accuracy against speed, on run 3.** Every setup labels run 3's 200 records. For each,
  the run records its agreement with the author on the 197, how many of the 31 junk it finds, its
  records per minute, and the share of the model on the graphics card.
- **Combinations,** scored from stage 1's saved answers with no further runs:
  - **a panel:** two setups label every record and a third settles the records where they differ
    on junk. Every choice of three is scored;
  - **a cascade:** a decision model labels every record, and those with a probability between 0.2
    and 0.8, or between 0.1 and 0.9, go to a chat model. Every pairing and both bands are scored;
  - **a jury:** the majority of any three setups.

  A combination's time comes from its parts' measured speeds and the share of records each
  handles: parts on different machines run together, parts on one machine in turn.
- **Stage 2: the full sets.** A setup or combination goes on to L and E when no other is both more
  accurate and faster on run 3, and when its estimated time for them is under 12 hours. Accuracy
  is the agreement on the 197, then the junk found. Stage 2 records the real times.
- **Reported for stage 2:** agreement, sensitivity and specificity against the Claude judges'
  final verdicts on L; agreement with the author on the fresh 30; the decision model's probability
  against the classifier's score on L; and the gate's decade and cell verdicts when the classifier
  is trained on a local setup's labels.
- **Two cautions.** Many combinations are tried on 197 records, so the best one looks better than
  it is: the choice is made on run 3 and its accuracy is read on L. And the fresh 30 were chosen
  by the Claude judges' verdicts, so they test a local setup less fairly than run 3 does.
- **Fit for labelling.** A local setup or combination is fit to label records in this project if
  it meets the three bars of step 1 and reaches a sensitivity of 0.80 and a specificity of 0.97
  against the Claude judges on L. What it is then used for is the author's decision.

## Storage

- `curated/judging/junk_gate/prompt.md`: the codebook.
- `data/review/junk_gate/`: the key, the counts, the author's answers, the labels and the results.
  A label is an item's verdict, kind, sentence and damage, with no note. Notes can quote the
  corpus, so they stay where they were written.
- `data/processed/junk_gate/`: each record's score and verdict and each usage's OCR score, the
  exclusions table, and the record vectors, written by DVC stages with a `junk_gate` section in
  `params.yaml`.
- Held-out words appear only under their sealed names.

## After a top-up (step 8)

- The classifier, unchanged, scores the new records. The screen and the confirmation run on every
  cell the top-up changes.
- The Claude judges label 300 drawn usages of the downloaded records (seed 20261410). If the
  classifier's sensitivity or specificity there falls under the quality bar, the author decides
  before the new cells are gated.
- The decade rule is not rerun: downloads are drawn by word, not by decade.

## What this design cannot do

- **Junk the classifier does not recognise is not flagged.** The screen sends the judges where the
  classifier sees an excess. A cell full of a kind of junk it misses passes. The checks left for
  inference are the second line.
- **Run 3 shaped the codebook,** and the fresh 30 are a small blind test.
- **Text that is the work's own but not the work's time** (a modern summary attached to an old
  work) reads as an abstract here.

## Sources

- Angelopoulos, Bates, Fannjiang, Jordan and Zrnic 2023, "Prediction-powered inference", *Science*
  382:669–674.
- Kim, Holst and Ginis 2026, "One in Eight OpenAlex Abstracts Has Integrity Issues",
  arXiv:2605.20168.
- Rao and Callison-Burch 2026, "Decision Models vs. LLMs as Rubric Judges: Cheaper, Faster, and
  Wrong in the Same Places", arXiv:2609.29769.
- Rhoda, Fernandez, Fitch and Lemeshow 2010, "LQAS: User Beware", *International Journal of
  Epidemiology* 39:60–68 (on which conclusion a small-sample rule should need strong evidence
  for).
- Rogan and Gladen 1978, "Estimating prevalence from the results of a screening test", *American
  Journal of Epidemiology* 107:71–76.
- van Strien et al. 2020, "Assessing the impact of OCR quality on downstream NLP tasks", ICAART.

## Amendment, 2026-11-27, before L and E are judged

- **What run 3 showed.** Under the codebook as first committed, the judges passed all three bars
  of step 1: 192 of 197 agreed with the author, 28 of the 31 junk records were found, and 2 of the
  166 abstracts were called junk. The author's second look at the 5 disputed records
  (`data/review/junk_gate/run3_second_look.json`) called all five abstracts: three the author had
  called junk on 2026-11-14, where the judges were right, and the two the judges called junk.
  Against the second look the judges found all 28 junk records and called 2 of 169 abstracts junk.
- **The pattern.** Both false junk records are a passage of an older philosophical or theological
  text standing as the record's text. The codebook listed "a quotation standing alone" as junk
  (`other_work`), and both judges followed it. The author called both abstracts, on 2026-11-14 and
  again on the second look: such a work is usually an edition, a translation or a study that opens
  with the text, so the text is the work's own, in line with the rule that an article's opening
  counts as an abstract (agenda 4b).
- **The change** (the author, 2026-11-27). The codebook now says that a passage of an older or
  primary text standing as the record's text is the work's own text, and junk only when the record
  plainly belongs to something else. `other_work` keeps a quotation used as an epigraph, a
  chronology and an interviewee's biography.
- **What follows,** as "If a bar fails" requires for a revised codebook. Run 3 is judged again
  under the amended codebook and step 1's three bars are checked again on it; the second look
  stays the reference for the judges' error rates. L and E have not been judged, so no other label
  is affected. The first judging's verdicts are kept on the runner, apart from the new ones.

## Second amendment, 2026-11-27, before L and E are judged

- **What the re-judging showed.** Under the amended codebook both judges agreed on all 200
  records, and step 1's bars held: 193 of 197 agreed with the author, 27 of the 31 junk records
  were found, and none of the 166 abstracts was called junk. The two records of the first
  amendment became abstracts. One record went the other way: r023, a 1957 newspaper page the
  author called junk on 2026-11-14, became an abstract.
- **The cause.** The first amendment's wording counted "a historical document's" text as the
  work's own, and an old newspaper page reads as one. The codebook's `archive_or_catalogue`
  already lists newspaper pages as junk, as did the author's review (agenda 4b), so the wording,
  not the case, was at fault (Claude's drafting error).
- **The change** (the author, 2026-11-27). "A historical document's" is dropped from the rule, and
  the rule adds that a newspaper page, a letter or another archive item stays junk, however old.
  r023 keeps the author's 2026-11-14 verdict as its reference, with no second look.
- **What follows,** as for the first amendment: run 3 is judged again under this codebook and step
  1's bars are checked again; the earlier verdicts are kept on the runner, apart from the new ones.

## Budget note, 2026-11-27, while L and E are judged

The overall cap of "The Claude judges" is lowered from 60 to 20 US dollars (the author): the API
balance available is less than 60 dollars, and other work draws on it. Each remaining run's cap is
set so that even its worst case (every answer at the maximum length) keeps the total within 20
dollars. The first judge of L and E had already started under its own cap of 20 dollars; its actual
spend counts toward the total. If the confirmation samples would pass the cap, the judging stops
and the author decides, as before. Nothing else changes.

## Third amendment, 2026-11-28, after the fresh 30

- **What the fresh 30 showed.** The author agreed with the judges on 25 of the 30 (the bar is 27),
  so step 3 fails (`data/review/junk_gate/fresh.json`). The judges called three records junk that
  the author called abstracts (S0213, S0624, S2709), and two records abstracts that the author
  called junk (S0177, S1577).
- **A second look, outside the plan.** The author looked again at the five records after seeing
  the judges' labels and Claude's reading of each against the codebook, so this look is not blind.
  It is a deviation from step 3, recorded in `data/review/junk_gate/fresh_second_look.json` and not
  used for any bar: step 3's figure stays the blind 25 of 30. The author now calls S0177 an
  abstract (an article's opening with epigraphs) and the other four junk: S0213 (chapter titles run
  together), S2709 (a society's report of a talk at its own banquet), S0624 (a bare quotation of a
  1940s colonial policy statement) and S1577 (a marked sentence that is mostly scanning damage).
- **The pattern.** In three of the five (S0177, S0213, S2709) the judges followed the codebook. Two
  showed gaps in it. For S0624 two rules pointed opposite ways: the rule for an older or primary
  text standing as the record's text, and the test of whether a reader learns what the work argues.
  For S1577 the rule "damage is not junk" did not foresee a sentence too damaged to be read.
- **The change** (the author, 2026-11-28).
  - A bare quotation of a person's statement, speech or policy, with nothing of the work's own, is
    junk (`other_work`). The rule for an older or primary text is otherwise unchanged.
  - Text of which fewer than half the words can be read is junk: a record that is mostly like that
    is `not_english`, whose description widens to "mostly not readable English", and a marked
    sentence like that is `other`. Lesser damage is still not junk.
  - The rule for news names a society's or a journal's own news; its meaning does not change.
  - The answer's fields and kinds do not change, so no code changes.
- **What follows,** as "If a bar fails" requires for step 3. Every label made under the old
  codebook is judged again by the same judges and adjudicator: run 3's 200 records and L and E's
  4,600. Step 1's three bars are checked again on run 3, and every figure read from L's labels (the
  decade rule, the bars for the classifier and the decision models) is computed again. A new 30 is
  drawn from the new labels with seed 20261409 and the author judges them blind. A second failure
  goes to the author. The earlier verdicts are kept on the runner, apart from the new ones.
- **Budget** (the author, 2026-11-28). Judging everything again costs about 9.50 dollars, nearly all
  that was left of the 20-dollar cap (10.51 dollars spent), so the overall cap rises to 30 dollars.
  Each run's cap is still set from its worst case so that the total stays within it.

## Deviation, 2026-11-28: the predictor

- **What the bars showed.** On the third amendment's labels, no predictor meets the bar of "The
  classifier" (at least 70% of junk found and at least 97% of abstracts cleared, on L, cross-fitted
  by source):

  | Predictor | Junk found | Abstracts cleared | Source |
  |---|---|---|---|
  | the classifier, pre-registered settings | 79/100 = 0.790 | 3,750/3,880 = 0.9665 | `metrics/junk_gate.json` (`8a013fc`) |
  | the classifier, settings chosen by nested cross-validation | 80/100 = 0.800 | 3,758/3,880 = 0.9686 | `classifier_settings.json` |
  | Decider Flash v1.3 (`pplx-decider-flash:4b`) | 87/100 = 0.870 | 3,760/3,880 = 0.9691 | `decision_model_bar.json` |
  | `d3:2b` | 87/100 = 0.870 | 3,758/3,880 = 0.9686 | `decision_model_bar_d3-2b-16k.json` |

- **Why the bar cannot separate the decision models.** Each model's cut-off is set to clear 97% of
  the training folds' abstracts, and the bar asks for 97% of the held-out folds'. A model as good as
  the bar lands on it and passes or fails by chance, within about 0.3 points. The two decision
  models do not differ. On the same records, the exact paired (McNemar) test gives p = 0.82: 81
  against 85 abstracts flagged by one model alone, and 11 against 9 junk records.
- **The classifier falls short by more than chance.** Its cut-off is set on the scores of inner
  models and moved to a model trained on more rows, whose scores spread differently. Four frozen
  encoder variants crossed with 36 classifier settings (C, class weight, cut-off target), chosen by
  nested cross-validation (`scripts/evidence/classifier_settings.py`, `2252e00`), raise it only to
  the second row above. Fine-tuning the encoder was not tried.
- **The change** (the author, 2026-11-28). A record is called junk when both decision models call
  it junk:
  - `d3:2b` screens and Decider Flash confirms;
  - each is asked the codebook's own-prose question alone;
  - each has its own cut-off by the pre-registered rule (clear 97% of L's abstracts, folds by
    source): L's records are called by their own fold's cut-offs, every other record by the cut-offs
    set on all of L.

  On L's review items this finds 77 of 100 junk records and clears 3,849 of 3,880 abstracts (0.770
  and 0.992), so it meets the bar. Each model's false alarms number about 115, but only 34 are
  shared, so their agreement clears far more abstracts than either model alone.
- **How it is applied.**
  - A new stage, `score_records`, scores every record behind a drawn usage with the screening model.
    The confirming model scores L and E's records and every record the screening model could call
    junk.
  - Each record is read as its kept text cut for length, with no sentence marked, as run 3's items
    were.
  - `build_junk_gate` sets the cut-offs on the stage's own scores of L, and the figures it reports
    on L are the gate's. They may differ slightly from the item-based figures above, whose items
    marked a sentence.
  - The decade rule, the screen, the cell rule and the exclusions are unchanged. Where they say
    "the records the classifier calls junk", they now mean "the records both decision models call
    junk".
  - The model variants differ only in context and batch size, which `params.yaml` sets for speed.
- **The classifier is removed.**
  - Its last figures stand above. Its training, its record vectors (`embed_records`) and its surface
    features are deleted.
  - What "The classifier" promised to report (false alarms by decade and by field, and each
    decade's gap between the judges' labels and the call) is reported for the agreement rule.
  - The local trial's comparison with the classifier's score is dropped.
  - After a top-up (step 8), the two decision models score the new records, with the cut-offs set on
    L kept.
- **For later pre-registrations.** A held-out bar must sit below the target the cut-off is tuned to
  by more than the bar's sampling noise, or the bar tests luck.

## Deviation, 2026-11-28: the local trial runs on the runner only

The trial's setups on the second machine (`gemma4:26b` and `qwen3.8:27b`, served from 24 GB of
shared memory) are dropped (the author, 2026-11-28). On that machine the 4B decision model answered
0.33 items a second at 81 to 85 °C. Models six or seven times larger would take days of a working
laptop at full heat for a meaningful sample, and the 27B model would not fit beside the machine's
other work without swapping. The runner's setups are unchanged, including `gemma4:26b` and `d3:9b`
partly in system memory. The trial does not change the gate's verdicts.

## Budget note, 2026-11-28, before the confirmation samples

The screen flags 126 of the 613 gated cells (`metrics/junk_gate.json`, `e3273ea`). Their samples
of 40 drawn usages need about 5,040 judgements, about 10.10 dollars with adjudication, just over
the 9.92 dollars left of the 30-dollar cap (20.08 spent). The overall cap rises to 36 dollars
(the author, 2026-11-28), so the pre-registered cell rule (40 usages per cell, failing at 9) is
kept for every flagged cell. Each run's cap is still set from its worst case, so the total stays
within it.

## Note, 2026-11-28: a possible check of the call by the author

The fresh 30 are the only blind test of the judges, and at 30 records a weak one. A further check
by the author is left to decide after the inference checks (the author, 2026-11-28). It is worth
the author's time only if the drift results turn out to depend on the junk exclusions, that is, if
predicted junk moves J or the measures differ with and without the exclusions. If it goes ahead,
it would be a targeted sample rather than a random one: about 50 records of the oldest decades that
the gate calls junk (does it remove real abstracts?) and about 50 that it keeps (does junk get
through?). Its design and how it is used will be written here before anything is drawn.

## Revision of the OCR check, 2026-11-28, before any drift is read

"OCR damage and the flags" allows the score one revision. This is it. Nothing above is edited: the
first score stays as reported, and where the text above says "OCR-heavy usages" it now means the
usages this section defines.

- **Why.** The first score reaches an area under the ROC curve (AUC) of 0.62 on L against a bar of
  0.75 (`metrics/junk_gate.json`). A look at L's sentences (2026-11-28) shows why:
  - the judges mark 14.5% of the 1950s' usages of real abstracts as damaged and 1.4% of the
    2020s', spread over about 2,000 journals;
  - in 68% of the damaged sentences the first score finds no unknown word. The damage left after
    the repairs is mostly at boundaries: a footnote number run into a word, a lost full stop that
    joins two sentences, a word split into two real words, stray symbols, dropped words;
  - the two judges agree on the mark (Cohen's kappa 0.90 on L, 0.87 to 0.95 in each decade).
- **The pilot** (`scripts/evidence/damage_detectors.py`,
  `data/review/junk_gate/damage_detectors.json`, `cd0b838`). On L's 4,000 sentences, with trained
  detectors cross-fitted over the junk call's five folds by source and trained on L and E:

  | Detector | AUC | AUC inside decades | Damaged found at its cut |
  |---|---|---|---|
  | the first score | 0.62 | 0.62 | 1.5% |
  | features: counts of boundary and character signals, unknown words, character shapes | 0.84 | 0.82 | 26.5% |
  | `d3-2b-16k`, the damage question | 0.84 | 0.84 | 40.7% |
  | Decider Flash v1.3 (`pplx-decider-flash:4b`), the damage question | 0.95 | 0.95 | 85.2% |
  | features and `d3-2b-16k` | 0.89 | 0.88 | 52.5% |
  | features and Decider Flash | 0.95 | 0.95 | 85.8% |

  Each detector's cut is the one defined below.

  The choice rule was fixed in the script before the run: among the detectors with an AUC of at
  least 0.78 on L and 0.73 inside decades, the one that finds the most damaged sentences at its
  cut, the cheaper one within 2 points. It picks Decider Flash alone.
- **The detector.** Decider Flash is asked the codebook's damage question about each drawn usage's
  sentence (`judge_ollama.build_damage_question`: what counts as damage is the codebook's
  `damaged` definition). The sentence is read as its record's item shows it between the marks, its
  part of the kept text, with the target in it. The model is not trained here and is given no
  decade, field or source. Its answer is the usage's damage probability.
- **The cut** (the author, 2026-11-28). OCR-heavy usages are those at or above the lowest
  probability where at least half of L's usages at or above it are marked damaged. It replaces the
  cut with the largest sensitivity plus specificity, which on L would flag a quarter of the usages
  for a subset one fifth damaged. One cut serves every decade. On L's review items it flags 13.8%
  of the usages (20% of the 1950s', 8% of the 2020s') and finds 85% of the damaged ones.
- **The stage.** `score_usage_damage` scores every drawn usage (about 16 hours on the runner, the
  author's choice over a distilled model), sets the cut on its own scores of L, and writes each
  usage's probability and flag (`usage_damage_scores`) and `metrics/damage_detector.json`. After a
  top-up it scores the usages it lacks, and the cut set on L is kept.
- **The test, read once.** The confirmation samples' damage marks (5,009 items) have been read by
  no one and by no script: the pilot and the stage read L's and E's alone. On those samples'
  usages, leaving out the works that are in L or E, the detector must reach:
  - an AUC of at least 0.75, the pre-registered bar, now on sentences the design never saw;
  - an AUC inside decades of at least 0.70 (each decade's area, averaged by its damaged count), so
    that it is not telling old sentences from new ones.

  Reported beside them, with no bar: the sensitivity, the specificity and the damaged share of the
  flagged at the cut, the share flagged in each decade, and the first score on the same usages.
  The cut is tuned on L to "half damaged", so that share is not a bar: a bar equal to its tuning
  target passes by chance (the predictor's deviation). The samples come from flagged cells, 40
  usages each, so their damage rate need not match L's. The test's script refuses a second run and
  a checkout that does not hold this section's commit.
- **If the test fails,** the OCR check at inference is reported as not testable, as "OCR damage
  and the flags" says.
- **The remedy** (the author, 2026-11-28). "The checks left for inference" said that OCR
  correction is considered if OCR-heavy usages move J. It is now: OCR-heavy usages are left out of
  the main measure in every decade, and both versions are reported. The text is not corrected.
  Most of the damage is not misspelt words, correctors change clean text and modernise old text
  (Ehrmann et al. 2026), and a corrected text would mean running the locked usages table again.
- **The author's check of the marks.** The damage marks come from the Claude judges alone, so the
  author judges 40 of L's usages from real abstracts blind: 5 in each decade, 20 marked damaged
  and 20 not, by the smallest `sha256(seed:item id)` with seed 20261411
  (`scripts/review/damage_check.py`, `data/review/junk_gate/damage_check.json`). Under 32
  agreeing answers of 40, the author decides before the test is read. Its result is appended here.
  - **Result (2026-11-28):** the author agrees with the judges on 38 of 40 marks (19 of the 20
    marked damaged, 19 of the 20 not; none unsure), above the bar of 32
    (`data/review/junk_gate/damage_check.json`, the answers in `damage_check_author.json`). One
    sentence the judges left unmarked holds a misspelt word (letters swapped and one added); one
    they marked the author reads as clean. The marks stand as the test's reference.
- **What this cannot do.** The judges and the detector are both language models, and the author's
  check is small. A long sentence is likelier to hold some damage, so more long sentences are
  flagged; inside each third of sentence length the detector still separates (AUC 0.93 to 0.97 on
  L). Sentences run together by a lost full stop stay in the text. One cut flags more of the
  early decades' usages than of the late ones', which is the damage's own slope.
- **Sources added.**
  - Nguyen et al. 2019, "Post-OCR error detection by generating plausible candidates", ICDAR:
    dictionary methods miss errors that form real words.
  - Ströbel et al. 2022, "Evaluation of HTR models without ground truth material", LREC.
  - The FineWeb-Edu classifier (Hugging Face, 2024): a small model trained on a large model's
    labels.
  - Ehrmann et al. 2026, "ICDAR 2026 HIPE-OCRepair competition on LLM-assisted OCR
    post-correction for historical documents": over-correction of clean text by language models.
  - Michail et al. 2025, "Cheap character noise for OCR-robust multilingual embeddings", Findings
    of ACL: noise anywhere in a sentence moves its vector.

## Amendment, 2026-11-29: the top-up for step 8's downloads, before any of its items is judged

"After a top-up (step 8)" fixed the rules. This section fixes how they are applied to the first
download (`curated/download_plans/2026-11-29.tsv`), before any downloaded record is scored by a
model or read by a judge. Nothing above is edited.

- **What is topped up.** 16 download cells of six development words (*attention*, *alignment*,
  *platform*, *embedding*, *component*, *consciousness*): 15,447 kept abstracts, with 14,448 drawn
  usages from 14,023 records. Of these records, 672 are also records of the regular samples.
- **The regular gate is frozen.** Its labels, cut-offs, decade rates, cells, exclusions and results
  stay as scored on 2026-11-28. `build_junk_gate` reads the regular samples alone for everything
  it wrote then: its three tables must come out identical, byte for byte.
- **The call on a downloaded record.**
  - A record that is also a record of the regular samples keeps its call.
  - Any other record is scored by the same two decision models, with the same codebook, question
    and rendering (`score_records` resumes, under its saved manifests). It is called junk when
    both probabilities reach the cut-offs set on all of L.
- **The 300.** Of all the downloads' drawn usages together, the 300 with the smallest keys under
  seed 20261410. The same judges label them (two judges and the adjudicator, the codebook of the
  third amendment, the settings of the confirmation samples). A usage that already has a label
  keeps it.
- **The bar on the 300,** record by record, against the judges' junk records: at least 70% of the
  junk records called junk and at least 97% of the abstracts cleared, as point estimates, each
  with its Wilson interval. With no junk record among them, the first share has no value and the
  second alone is checked.
- **Under the bar, the author decides** before the top-up's cells and exclusions are used. The
  scorer still writes its results, marked as waiting for that decision.
  - The downloads are of the 1990s to the 2020s, where 0.5% to 3% of the regular drawn usages come
    from records called junk. So the 300 will hold only a few junk records, and their share found
    is a weak estimate: it mostly tests whether real abstracts are cleared.
  - Claude's advice for that decision, written now: keep the call if the abstracts cleared meet
    the bar and the interval of the junk found still holds 0.70; otherwise read the missed junk
    records before deciding.
- **The cells.** A cell is a downloaded word in a decade, over that word's download cells: 14
  cells, each with more than 100 drawn usages.
  - **The screen:** x is the cell's drawn usages from records called junk, and q the decade's rate
    in the regular samples (`metrics/junk_gate.json`, `decade_rates`). The cell is flagged when a
    count of x or more has a probability under 0.01 in a binomial draw of the cell's size at rate
    q.
  - **The confirmation:** for each flagged cell, its 40 drawn usages with the smallest keys under
    seed 20261404; a usage already labelled keeps its label. The cell fails at 9 or more junk
    usages.
- **One draw, one round of judging.** The screen does not read the judges' labels, so the 300 and
  the flagged cells' samples are drawn together and judged together: at most 860 items. A usage
  in both is one item.
- **The exclusions.** The decade rule failed, so the remedy covers every word: every drawn usage of
  a download from a record called junk is excluded. A failing cell is reported; its usages from
  records called junk are already excluded.
- **Not rerun, not computed.** The decade rule is not rerun, as fixed above. The first OCR score
  is not computed for the downloads, since the revision replaced it. `score_usage_damage` scores
  the usages it lacks with the cut set on L, and reports the downloads apart from the regular
  samples.
- **Scored once.** `score_junk_gate.py topup` scores the top-up from a checkout that holds this
  section's commit, and refuses a second run.
- **Storage.** `data/review/junk_gate/topup_2026-11-29/` holds the draw's key and counts, the
  labels and the results. The exclusions are
  `data/review/junk_gate/exclusions_topups/topup_2026-11-29.parquet`, tracked by DVC. The stage
  writes the downloads' calls and cells beside the regular ones
  (`data/processed/junk_gate/download_records.parquet`, `download_cells.parquet`).
- **Budget.** The confirmation samples cost 2.12 dollars per 1,000 items for the two judges. At
  most 860 items cost under 2 dollars with the adjudicator. Each run's cap is set from its worst
  case, so the total stays within the 36-dollar cap (30.88 dollars spent).
- **Bets** (Claude's, before any downloaded record is scored):
  1. Between 0.3% and 1.5% of the 13,351 new records are called junk (40 to 200).
  2. The 300 hold at most 6 junk records, and at most 4 of their abstracts are called junk.
  3. At most 2 of the 14 cells are flagged, and none fails.
  4. The top-up excludes fewer than 250 usages.

## Results

### The gate, scored 2026-11-28

Scored once from the amendment `9c76951` (`data/review/junk_gate/results.json`, `48dd561`). The
gate fails by its own rules: two decades carry more junk than the rest. So the remedy it fixed in
advance applies, and the usages of every record the call names junk are left out of the main
measure, for every word.

- **The judges' calibration.**
  - Step 1, run 3's records: 194 of 197 agree with the author (bar 178), 28 of 31 junk records
    found (bar 27), 0 of 166 abstracts called junk (bar 6, `calibration.json`).
  - Step 2, the author's second look at the disputes: against it, the judges find all 28 junk
    records and call none of 169 abstracts junk (`run3_second_look.json`).
  - Step 3, the fresh 30: 25 of 30 (bar 27) failed and led to the third amendment. The redrawn 30
    under it: 29 of 30, passed (`fresh.json`, `fresh_redraw.json`).
- **The labels.** L (4,000 usages) and E (600), then the confirmation samples (5,009). The two
  judges agree on 4,581 of L's and E's 4,600 items and on 4,980 of the confirmation's 5,009; the
  adjudicator settles the rest. Of L's 4,000 items, the judges call 101 records junk and 17 mixed;
  with 27 marked sentences that are not the work's own, 128 usages (3.2%) are junk usages. Spent:
  30.88 dollars of the 36-dollar cap.
- **The call** (both decision models must agree; "Deviation, 2026-11-28: the predictor"), on L,
  cross-fitted by source (`metrics/junk_gate.json`):
  - junk found: 87 of 100 records (0.870, Wilson interval 0.790 to 0.922);
  - abstracts cleared: 3,835 of 3,880 (0.988, 0.985 to 0.991): the bar is met;
  - 11,459 of the 445,687 records behind drawn usages are called junk (2.6%);
  - false alarms by decade: 2.6% of the 1950s' and 1960s' abstracts, 0.2% to 1.8% of the later
    decades', so the exclusions take slightly more real abstracts from the oldest decades;
  - the judges' labels minus the call, by decade: every interval holds 0.
- **The decade rule** (L's junk usages of 500 per decade; bar 52; Fisher's exact test of each
  decade against the others at 0.05/8):

  | Decade | Junk usages | Corrected share (interval) | p against the rest | Result |
  |---|---|---|---|---|
  | 1950s | 31 | 6.0% (4.4 to 8.7) | 0.00015 | fails the comparison |
  | 1960s | 30 | 5.8% (4.2 to 8.4) | 0.00037 | fails the comparison |
  | 1970s | 15 | 2.7% (1.8 to 4.9) | 0.65 | passes |
  | 1980s | 15 | 2.7% (1.8 to 4.9) | 0.65 | passes |
  | 1990s | 20 | 3.7% (2.6 to 6.1) | 0.17 | passes |
  | 2000s | 7 | 1.1% (0.7 to 2.9) | 1.00 | passes |
  | 2010s | 7 | 1.1% (0.7 to 2.9) | 1.00 | passes |
  | 2020s | 3 | 0.3% (0.2 to 1.8) | 1.00 | passes |

  Every decade is under the bar of 52; the 1950s and 1960s fail the comparison.
- **The cell rule.** Of the 788 word × decade cells, 613 hold at least 100 drawn usages and are
  gated; the screen flags 126. In their samples of 40, one cell fails (`held-out:7dc7c59f90ed`,
  1990s, 9 junk usages: the threshold). The median flagged cell holds 2, and 19 hold none: the
  junk is spread over the words of a decade, not gathered in some of them.
- **The exclusions.** A decade fails, so the scope is every word: 20,928 drawn usages (2.0%) of
  11,459 records, over all 99 words (`data/review/junk_gate/exclusions.parquet`, registered in
  DVC, `2a17f58`). The main measure leaves them out; the measures are reported with and without
  them, and the inference check of whether predicted junk moves J runs as written.
- **What the gate does not settle.**
  - The labels come from Claude judges calibrated against one author.
  - Junk sentences inside real abstracts are not excluded: 27 of L's 4,000 usages are a sentence
    the judges call `other` in a record they call an abstract.
  - The call's false alarms are higher in the 1950s and 1960s.
  - The OCR check is revised (above); its one-time test passes (below).

### The OCR check's revision, tested 2026-11-29

- **The stage.** `score_usage_damage` scored all 1,055,201 drawn usages on the runner in about 16
  hours (2026-11-28 22:31 to 2026-11-29 14:16). 1,027 answers failed on the first pass and were
  scored on the second, which the stage allows. The lock is `ff535c9`.
- **On L** (`metrics/damage_detector.json`, where the cut is set): an AUC of 0.954, and 0.950
  inside decades. The cut is a probability of 0.061. It flags 13.8% of L's usages and finds 85.2%
  of the damaged ones.
- **The test, read once** from the revision `481984c` (`data/review/junk_gate/ocr_check.json`,
  `7a54185`). It used 4,958 of the confirmation samples' usages, leaving out the works in L or E;
  457 of them are marked damaged.
  - An AUC of 0.942, against the bar of 0.75.
  - An AUC inside decades of 0.942, against the bar of 0.70. The test passes.
  - At the cut, with no bar: 16.6% are flagged. The cut finds 85.1% of the damaged usages
    (sensitivity) and leaves 90.4% of the undamaged ones unflagged (specificity); 47.3% of the
    flagged usages are damaged.
  - The first score, on the 4,825 of these usages that have one: an AUC of 0.628.
- **The OCR-heavy usages:** 115,071 of the 1,055,201 drawn usages (10.9%). Each decade's share is
  below, beside the test's usages. The test's samples come from flagged cells, so their damage
  rates need not match the corpus's.

  | Decade | OCR-heavy share of drawn usages | Test usages | Marked damaged | Flagged in the test |
  |---|---|---|---|---|
  | 1950s | 20.3% | 347 | 47 | 19.6% |
  | 1960s | 17.6% | 273 | 33 | 19.1% |
  | 1970s | 14.5% | 787 | 118 | 21.9% |
  | 1980s | 11.5% | 827 | 96 | 17.8% |
  | 1990s | 11.4% | 941 | 85 | 16.6% |
  | 2000s | 11.3% | 875 | 46 | 13.8% |
  | 2010s | 10.7% | 515 | 15 | 10.9% |
  | 2020s | 6.6% | 393 | 17 | 13.0% |

- **What follows.** The OCR check is testable at inference. By the remedy fixed above, OCR-heavy
  usages are left out of the main measure in every decade, and both versions are reported. The
  flag is generous by design: about half of the flagged usages are damaged, and about 15% of the
  damaged ones are not flagged.

### The top-up for step 8's downloads, scored 2026-11-29

Scored once from the amendment `8977e82`
(`data/review/junk_gate/topup_2026-11-29/results.json`, `61d4391`). The top-up passes.

- **The call.** The two decision models scored the 13,351 new records; 129 reached the screening
  model's lowest cut-off and went to the confirming model. 67 of the 14,023 download records are
  called junk (0.5%): 59 new ones, and 8 that are also regular records and keep their call.
- **The 300.** The two judges agree on every item, so the adjudicator had none. They call all 300
  records abstracts. One marked sentence is not the work's own, and 15 are marked damaged.
  - Abstracts cleared: 299 of 300 (0.997, Wilson interval 0.981 to 0.999), against the bar of
    0.97. The bar is met.
  - Junk found: no value, since the 300 hold no junk record. Only the abstracts cleared are
    checked, as the amendment fixed.
- **The cells.** None of the 14 is flagged, so no confirmation sample was drawn:

  | Word | Decade | Drawn usages | From records called junk | Regular decade rate | Tail probability |
  |---|---|---|---|---|---|
  | *alignment* | 2010s | 1,310 | 4 | 0.8% | 0.995 |
  | *alignment* | 2020s | 938 | 1 | 0.5% | 0.989 |
  | *attention* | 1990s | 1,020 | 13 | 3.2% | 1.000 |
  | *attention* | 2000s | 1,347 | 8 | 1.6% | 1.000 |
  | *attention* | 2010s | 2,005 | 3 | 0.8% | 1.000 |
  | *attention* | 2020s | 1,624 | 2 | 0.5% | 0.996 |
  | *component* | 2010s | 673 | 1 | 0.8% | 0.996 |
  | *component* | 2020s | 680 | 1 | 0.5% | 0.962 |
  | *consciousness* | 2010s | 711 | 6 | 0.8% | 0.539 |
  | *consciousness* | 2020s | 714 | 7 | 0.5% | 0.059 |
  | *embedding* | 2010s | 642 | 1 | 0.8% | 0.995 |
  | *embedding* | 2020s | 789 | 0 | 0.5% | 1.000 |
  | *platform* | 2000s | 570 | 11 | 1.6% | 0.336 |
  | *platform* | 2010s | 1,425 | 9 | 0.8% | 0.835 |

- **The exclusions.** 67 drawn usages of the downloads, of every word: *attention* 26,
  *platform* 20, *consciousness* 13, *alignment* 5, *component* 2, *embedding* 1
  (`data/review/junk_gate/exclusions_topups/topup_2026-11-29.parquet`, registered in DVC,
  `adb0df1`).
- **The damage detector** scored the 13,792 usages only the downloads hold, with the cut set on
  L. 1,085 are OCR-heavy (7.9%: 11.5% of the 1990s' and 5.5% of the 2020s'), against 10.9% of the
  regular samples' usages (`metrics/damage_detector.json`, `downloads`).
- **The regular gate is unchanged.** The stage's three regular tables are byte-identical to the
  snapshot taken before the runs. The regular rows of the damage scores and the regular sections
  of both metrics files are identical.
- **Spent:** 0.59 dollars on the two judges. The gate's total is 31.47 dollars of its 36-dollar
  cap.
- **The bets** all held: 59 of the 13,351 new records are called junk (bet: 40 to 200); the 300
  hold no junk record and one abstract called junk (bet: at most 6 and at most 4); no cell is
  flagged (bet: at most 2); the top-up excludes 67 usages (bet: under 250).
- **What the top-up does not settle.** The 300 hold no junk record, so they do not test whether
  the call finds junk in downloaded text. They show that junk is rare there: with none in 300
  records, its share is under about 1% at 95% confidence. They also show that the call does not
  remove real abstracts. A downloaded record is one that holds the word in a late decade, which is
  why it is rarely junk.
