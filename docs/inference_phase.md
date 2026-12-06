# The inference phase: two tracks, detection first

*Plan of record for the inference phase, approved by the author on 2026-11-30. Each step's own
document records its pre-registration and results; this file is updated when the plan changes.*

## Context

**Where we are.** The preprocessing phase is closed. The version of record is the lock at
`712dc0e`: the corpus, the usages table, the junk exclusions, the OCR-heavy flags, the usage pools
and the comparisons (10 development, 46 held-out).

**What this phase does.** It measures whether a word's use changed between two periods, and proves
first that the measure and the sample can be trusted.

**What prompted this plan.** The author asked for research before planning. The literature review
of 2026-11-30 (`docs/review_inference_literature_2026-11-30.md`, 66 sources, every finding checked
against its source) found problems in two places.

*In the measure:*
1. **Nobody has tested our measure, J.** The usual measure (APD) follows a word's variety of
   uses, which supports J. But no paper evaluates J, so we must validate it before using it.
2. **J has three risks:** it may follow word frequency, it cannot see a word that only broadens,
   and its power at small samples (50 usages) is unknown.
3. **The benchmark cannot rank measures** (37 to 46 words), and the synthetic set must be rebuilt
   from real related senses.

*In the earlier phases, mostly in how the corpus was collected:*
4. **Field labels** come from OpenAlex's classifier, which is noisy.
5. **The mix of journals in a cell can shift between periods,** because which abstracts exist
   depends on the publisher and the date. A shift in the mix can look like a change in a word.
6. **Held-out samples go down to 50 usages,** and **targets and controls are sampled
   differently** (word downloads against regular samples).

The cleaning, the junk gate, the OCR flags and the matching rules already cover the review's other
findings.

**The author's decisions (2026-11-30).**
- **Two tracks, across all phases.** The current design runs to the end as the main analysis. A
  second design, built from the findings, runs beside it. Both are frozen before the held-out
  words are measured, because those words can be used only once.
- **Audit first, then size the redesign.** The corpus's weaknesses are measured on our own data
  first. A bar fixed in advance decides how much of the earlier phases Track B rebuilds.
- This plan details detection; senses and static models are outlined.
- Broadening is reported beside J, and nothing is claimed from it.

**One correction to the review.** It advises restating the held-out pass rule as a
partial-conjunction test. That test is for claims about how many screened words changed. Our pass
rule is about the method's two error rates on words whose status is documented, so counts with
Wilson intervals stay the right statistic.

## The two tracks

| | Track A: the current design (main analysis) | Track B: the redesign (second analysis) |
|---|---|---|
| **Sample** | The version of record: regular samples, and word downloads for the rare targets | Decided by the audit (step I1): the current corpus re-cut to journals present in both periods, or a new sample drawn by redesigned rules |
| **Measure** | J | One measure built from the findings, chosen at step I7 |
| **Decision** | The rank test against matched controls, shuffles as the floor, the BCa interval | The same |
| **Role at the confirmation** | The pass rule applies to it | Reported beside it with the same statistics |

**Track B's sample, if the audit says a re-cut is not enough.** New downloads for the compared
words and their controls, drawn year by year from a fixed list of journals per field, the same way
for targets and controls, sized by the power table. They run through the existing download path
(step 8's). This gets a short plan of its own when the audit's result is known.

*Amended 2026-12-05 (the author):* the audit gave Track B a new sample (I1, "Result"). Its
journals are chosen by coverage, not repaired from other sources:
- **The list.** A field's list takes only journals whose works have an abstract in OpenAlex at a
  share above a floor in both periods of a comparison. The sample is drawn from those journals'
  works with an abstract, the same way for targets and controls.
- **Springer Nature** is added through the publisher's own API only if a probe shows that it
  returns the abstracts of closed articles evenly across decades. A journal taken this way takes
  all its years from the API, never some years from each source. **Elsevier** stays out unless an
  entitled route to its abstracts is found.
- **Not chosen: filling gaps** from Crossref, PubMed, Europe PMC and Semantic Scholar. They return
  about one missing abstract in six, mostly from journals PubMed indexes and more often in recent
  decades, so they would shift the mix again (`docs/corpus_audit.md`, "Other sources of
  abstracts" and "Track B's sources").
- **What Track B then answers:** change within journals whose abstracts are evenly available, a
  narrower question than Track A's, and its report says so. A comparison whose periods leave too
  few journals above the floor is reported as not measurable by Track B; Track A still measures
  it.
- **Fixed in Track B's own plan,** before the probe runs and before any vector of its sample is
  read: the floor's value, the probe and its bar, and the sample's size from the power table.

*Approved 2026-12-05 (the author):* Track B's own plan is `docs/track_b_sample.md`. It uses Track
A's n for each comparison, with I7's power table reading what a smaller supply can show.

**Track B's measure,** chosen on practice material only, among three candidates fixed now:
1. **A whole-distribution measure,** sensitive to a change of spread as well as of place: the
   energy distance with plain distances (Székely and Rizzo). It answers J's blind spot.
2. **A novelty measure,** for a sense that arrives: how far the late usages sit from their nearest
   early usages, less the same distance inside the early period (after the usage-level measure of
   Goworek and Dubossarsky 2026). Our documented changes are mostly arrivals.
3. **A sense-share measure:** the usages of both periods clustered once (spectral clustering on
   the encoder's similarities, the best clusterer in Schlechtweg et al. 2025), then the divergence
   between the two periods' cluster shares. This is how the benchmarks define graded change.

*The choice rule, fixed now:* the candidate that detects the largest share of planted changes at
the test's level, averaged over 50, 100, 250 and 500 usages per period, with false alarms on the
distractors near that level. On a tie, the simpler one (in the order above).

**How the two are read.** Where the tracks disagree on a word, both results are shown. Nothing is
picked after the held-out run. The two cross combinations (J on Track B's sample, Track B's
measure on the current sample) are reported as checks, so a difference between the tracks can be
traced to the sample or to the measure.

## The steps

Each step's bar is committed in its own document before the step runs. The plan of record becomes
`docs/inference_phase.md`.

| Step | Produces | Must not read |
|---|---|---|
| I0 Records | The review folded into `docs/related_work.md`; dated amendments in the agenda; `docs/inference_phase.md`; the steps in `docs/progress.yaml` | |
| I1 Corpus audit | Each comparison's journal mix and its shift between periods, field purity, abstract coverage, how targets and controls are sampled; the decision on Track B's sample | Any vector |
| I2 Vectors | The vector store and the encoding stage; the benchmark's vectors; the development targets' samples, encoded | Any distance on corpus vectors |
| I3 Measures on the benchmark | The statistics module; J and the other measures on DWUG EN; planted changes built from its human sense clusters; power at 50 and 100 usages | The corpus |
| I4 Control usages | Candidate control words; their usages, junk calls, damage flags and vectors, in new tables | Any target vector |
| I5 The junk gate's checks | The pre-registered subset checks, as ratios only; what the main measure leaves out | Any single word's change |
| I6 Control sets | Eligible controls under I5's exclusions; the author's review without scores; the frozen sets | Targets' late periods |
| I7 Measures on the corpus | Planted changes on control words; power of the full test at 50 to 500 usages; the confound checks; Track B's measure chosen | Any target's change |
| I8 Development | Both tracks on the 10 development comparisons | Held-out words |
| I9 Confirmation plan | Both tracks frozen, the test's level, the pass rule, the power estimate, the checklist against leakage | Held-out vectors |
| I10 Confirmation | Held-out controls, then the held-out comparisons measured once, by both tracks | |

Track B's sample is built between I1 and I8. Later, each with its own plan: the yearly series
(experiment 3), the static models (agenda 6b), the exploratory experiments, and the senses (agenda
7a and 7).

## I0: records (docs only)

- Fold the review's sources into `docs/related_work.md`, each marked read or abstract only.
- Dated amendments in `docs/decision_agenda.md`: the two tracks; the audit; the validation before
  any target is read; spread reported beside J; the benchmark on DWUG EN's newer version with
  intervals and a frequency baseline; the redesigned synthetic set; the review's options for the
  sense stage.
- Tidy the nine out-of-date lines the survey found in the agenda (for example *having* still
  listed as a stable check, the example pass rule of 16 of 20).

## I1: the corpus audit

It reads metadata and counts only: the OpenAlex records we already hold for every work (journal,
publisher, open access, type, year, topic), the usages table and the pools. Held-out comparisons
appear under their sealed names.

**What it measures.**
1. **Journal mix.** For each comparison and each cell pair: how each period's usages spread over
   journals and publishers, the divergence between the two periods' mixes, and how many usages
   come from journals present in both periods.
2. **Field purity.** How well a work's field label agrees with its journal's usual field, and the
   classifier's own confidence where our records hold it. A small blind reading by the author is
   added only if the two disagree.
3. **Coverage.** OpenAlex's counts of works with and without an abstract, by field, decade and
   publisher (a few hundred counting requests, inside the free daily budget).
4. **Targets against controls.** For downloaded targets: how their years, journals and publishers
   differ from the regular cell their controls come from.

**The bar that sizes Track B** (fixed in `docs/corpus_audit.md` before the audit runs). Track B
re-cuts the current corpus if at least 8 of the 10 development comparisons keep 500 usages per
period from journals present in both periods, and at least 18 of the 21 measurable held-out
changes keep 50. Otherwise Track B gets a new sample. Field labels and coverage are reported,
with thresholds that flag a comparison for the author.

**Code.** `src/interpretant/review/corpus_audit.py`, a pipeline and a stage `audit_corpus` writing
a table and `metrics/corpus_audit.json`. It reuses the staging tables
(`catalog/staging.py`), `catalog/comparisons.py` and `usages/usage_pools.py`.

**Result (2026-11-30)** (`docs/corpus_audit.md`, "Results"; `001c319`). The bar fails: 4 of the 10
development comparisons keep 500 usages in the re-cut, and 20 of the 21 measurable held-out
changes keep 50. **Track B gets a new sample,** planned on its own. The audit also found that
OpenAlex holds an abstract for very few works of two large publishers (under 5% through the 2000s,
13% to 37% in the 2020s), so that plan must decide whether abstracts come from other sources too.

## I2: the vector store and the encoding stage

- `src/interpretant/embeddings/encoders.py`: the `XLLexeme` encoder and its input preparation,
  moved from `src/interpretant/drift/pairs.py:89-175` with the pinned revision and the 128-token
  window; call sites updated.
- `src/interpretant/catalog/vectors.py`: the store of agenda 4.6. One Parquet folder per encoder
  and word (held-out words under their sealed tokens), one row per content key, 16-bit floats
  (polars stores them), read as 32-bit; it lists the keys it lacks.
- `src/interpretant/usages/samples.py`: draws each comparison's n usages per period from its pool
  by a seeded key, in two versions: the main one (without junk and OCR-heavy usages) and one with
  everything, which I5 needs. A control copies the target sample's mix of fields and decades. A
  journal filter gives Track B's re-cut.
- Stages `draw_samples`, `encode_usages` (`persist: true`) and `encode_benchmarks`, each with its
  pipeline, command and runner job. `draw_samples` refuses held-out comparisons until the
  confirmation plan's commit is in the checkout (the logic of `pipelines/preregistration.py`).
- `params.yaml`: `encode_usages` (encoder, revision, batch) and `detect_change` (seeds, shuffles,
  bootstrap resamples, the provisional level).
- **Bar.** A trial first. Encoding twice gives the same vectors. DWUG EN's usages encoded by the
  new stage reproduce round U (J 0.54, APD 0.864, within 0.01).

**Result (2026-12-01).** The bar is met. Code `b0cef98`, `9bfbbd0`, `01a3b9b`; the check
`scripts/evidence/check_benchmark_store.py` (`6a7aacf`), its record
`data/review/benchmark_store_check.json` (`7387cf0`).
- **The finished stages.** The 16 stages whose only change was code added to shared modules were
  recorded with `dvc commit`, not rerun (`820efb2`). All 17 stages in the lock kept their recorded
  outputs.
- **The trials.** 50 usages of each store were encoded first (`2cda78e`, `43c4f59`).
- **The samples** (`2646178`, `metrics/samples.json`). Every development comparison draws 500
  usages per period in both versions. The tightest pool is *platform* in communication in the
  2000s: 508 usages in the main version.
- **The stores.** DWUG EN has 9,107 usages over 46 words, encoded in 42 seconds (`25e272c`). The
  samples have 10,853 content keys over 8 words, encoded in 48 seconds (`d0dccbf`).
- **Round U reproduced.** The agreements with the graded change score are APD 0.864, PRT 0.650 and
  J 0.539. They are equal to round U's to the third decimal, and to the computation on round U's
  own vectors to 16 digits. The 16-bit store changes no word's rank.
- **Against round U's vectors:** the lowest cosine similarity over the 9,107 usages is 0.9999998.
- **Encoding twice.** 200 usages encoded again: 118 identical, and the lowest cosine similarity is
  0.9999999. The others differ in the last bits of the 16-bit floats, by at most 0.002.

## I3: the measures on the benchmark (no corpus data)

- `src/interpretant/detection/contextual.py`: J from sums of unit vectors, APD, the distance
  between mean vectors, the within-period spread (ported from
  `scripts/evidence/second_review/decision_rule.py` and `spread_check.py`), and Track B's three
  candidates.
- `src/interpretant/detection/significance.py`: the rank test, the period shuffles
  (`scipy.stats.permutation_test`), the BCa interval resampling abstracts
  (`scipy.stats.bootstrap`), the false discovery corrections
  (`scipy.stats.false_discovery_control`). The agenda's simulations become its unit tests.
- `src/interpretant/evaluation/`: the DWUG loaders (moved from `drift/pairs.py`), with its sense
  clusters and judgements; the synthetic changes; the metrics (intervals over words, leaving one
  word out, power tables). Runners in `experiments/`, reports in `reports/`.
- **Benchmark.** J, APD, the mean-vector distance and spread side by side on DWUG EN, with
  intervals, a baseline from the frequency ratio alone, periods shuffled, at 50 and 100 usages.
- **Planted changes from real senses.** A share of 0, 10, 20, 30 or 50% of one human sense
  cluster is moved between two artificial periods balanced by era: a sense gained, or gained as
  another is lost; closely and distantly related senses apart. A spread-only case: J should stay
  flat and spread should rise.
- **Stopping rule.** If J does not detect the largest planted change in 90% of repeats at 100
  usages, stop and plan again.

*Noted 2026-12-05:* DWUG EN 3.0.0 is fetched (the author's yes; Zenodo, md5 checked; under
`data/external` on the runner and never in git, since its licence forbids redistribution). It
holds the same 46 words and the same 9,107 usages as 2.0.1 (identifier, text, target position and
period identical) and 68,887 judgments against 46,454, so only the sense clusters and the graded
change differ. The stored vectors serve both versions. The benchmark scores against 3.0.0; 2.0.1
stays for the comparison with round U. No change score of 3.0.0 is read before the benchmark's
bets are committed.

*Pre-registered 2026-12-05:* `docs/benchmark_measures.md` (pre-registrations 2 and 3).
*Amended 2026-12-05 (the author):* the stopping rule applies at 50 usages per period, since two
artificial periods of 100 usages would need a word's whole pool of 200.

## I4 to I6: the controls

**The problem.** Control words are not in the usages table, which holds only the 99 target
words. They need usages of their own, filtered exactly like the targets'. Everything goes to new
tables; the version of record stays byte-identical.

1. **Candidates** (`usages/candidate_census.py`): from the static view's counts per regular cell,
   same part of speech, never a target or a held-out word. For a regular target, frequency within
   the band. For a downloaded target, the cell's frequent words with enough usages.
2. **Usages** (`pipelines/build_control_usages.py`): `build_usages`
   (`pipelines/build_usages.py:180`) run on the candidate list into a `control_usages` table,
   through two added options, so the matching is the targets' own.
3. **Junk calls** (`pipelines/call_control_records.py`): records not yet scored go through
   `score_pass` (`pipelines/score_records.py:179`); `call_download_records`
   (`pipelines/build_junk_gate.py`) calls them with the cut-offs set on L, which must come out
   equal to the gate's.
4. **Damage flags** (`pipelines/score_control_damage.py`): the detector of
   `pipelines/score_usage_damage.py`, reusing a sentence's score where it exists, and stopping
   for each control once n usages are clean under the strictest set of exclusions I5 could choose.
5. **Vectors**, then **eligibility** (`detection/controls.py`): the spread band, at least n
   usages, flags for names and capitals. The author reviews the proposal without any change score;
   the sets are frozen in `curated/comparison_controls.tsv`.

**I5, between usages and eligibility.** The junk gate's checks are already pre-registered
(`docs/junk_gate.md`, "The checks left for inference"). A scorer runs once and prints ratios only.
Its outcomes fix what the main measure leaves out, for targets and controls alike.

## I7: the measures on the corpus, before any target is read

- **Planted changes on control words:** a share of a control's late usages replaced by the same
  word's usages from another field, near (AI and computer science) to far (AI and philosophy).
  The planted word is ranked against the other controls, as a target would be.
- **Power:** 200 repeats for each size of change at 50, 100, 250 and 500 usages; false alarms with
  nothing planted; the same for Track B's three candidates.
- **Distractors:** injected OCR noise, a one-year spike, a late sample of short sentences, and a
  shifted journal mix (from the audit).
- **Confound checks across the controls:** J against frequency, change of frequency, spread,
  sentence length, the word's place in the sentence, the OCR-heavy and capitalised shares; J again
  on standardised vectors.
- **Proposed bars** (fixed in the document first): J's rank correlation with frequency across
  controls under 0.2; false alarms near the level; a planted share of 30% found at least 80% of
  the time at 500 usages.
- **If a bar fails for J:** one revision before any target is read, chosen by the author from a
  list fixed in the document. Track B does not replace it.

*Amended 2026-12-05 (the author):* two additions from the audit (`docs/corpus_audit.md`, "What
follows"), fixed with the confound bars (pre-registration 6). The shifted journal mix is built at
the size the audit measured: a control's late sample re-weighted so that its open-access share
rises by 15 to 30 points. And the change of the open-access share between periods joins the
confound checks across controls, with the share in home journals and the share with no journal.

## I8 to I10, in brief

- **I8 Development.** Claude's bets first. Then the 10 comparisons by both tracks and the two
  cross combinations: the measure with its interval, the rank test, the shuffles, and spread
  beside them. The four documented changes should be found and the three stable checks not.
- **I9 Confirmation plan.** From I7's power table and the held-out sample sizes: both tracks
  frozen, the level, the pass rule on Track A, the checklist against leakage, what the three
  unmeasurable changes mean, and whether held-out words need downloads.
- **I10 Confirmation.** Held-out controls under sealed names (the I4 pipeline again, 12 to 20
  hours on the runner), then the run, once.

## Pre-registrations, in order

1. The audit's measures and the bar that sizes Track B (before I1).
2. Benchmark bets and the benchmark's scorer (before I3).
3. The synthetic construction, its grades, the power bars and the stopping rule (before I3).
4. The control rules: order, bands, the stopping point, reasons for replacement (before I4).
5. A dated amendment to `docs/junk_gate.md` and the checks' scorer (before I5).
6. The confound bars and Track B's choice rule (before I7).
7. Bets for each development comparison, and the frozen methods' commit (before I8).
8. The confirmation plan (before any held-out usage is encoded).
9. The held-out control sets (before I10's run).

## Decisions that are the author's

Approving this plan settles the first three. The rest come up at their step.

1. **The junk gate's checks leave held-out words out.** The pre-registered text says "all words".
   Including held-out words would let them shape the method before their confirmation. The
   amendment restricts the checks to the development comparisons and their controls.
2. **Standing rule for the version of record.** New catalog entries and added options change the
   recorded code of finished stages. After each such edit, `dvc status` must show only code
   dependencies changed; the stages are then recorded with `dvc commit`, never rerun.
3. **Sentence scores are reused.** A control usage in a sentence the damage detector already
   scored takes that score.
4. **Track B's sample,** after the audit: the re-cut or a new sample, by the bar. *Settled
   2026-12-05:* a new sample, its journals chosen by a coverage floor, with Springer Nature added
   through its API if a probe passes (amendment under "The two tracks").
5. **Downloading DWUG EN's newer version** (a public dataset, for I3): asked before it is fetched.
   *Settled 2026-12-05:* fetched (I3, note of that date).
6. **Fewer than 40 eligible controls** for a comparison: accept fewer, widen the band, or lower n.
7. **An I5 outcome may take a development period under 500 usages** (*platform* in communication
   in the 2000s holds 508): n falls to the pool, or the author decides.
8. **If J follows frequency** at I7: the revision to apply.
9. **If power at 50 usages is too low** at I9: download held-out words, or state what the set can
   show.

## Runtime and cost

- I1: minutes on the runner; a few hundred counting requests to OpenAlex.
- I2 and I3: minutes on the GPU (the encoder runs at about 1,600 usages a second), 1 to 3 hours of
  CPU for the simulations.
- I4: about 45 minutes of tagging, 25 minutes of record scoring, 3 to 7 hours of damage scoring,
  7 minutes of encoding.
- I7: 3 to 5 hours of CPU.
- I10: 12 to 20 hours on the runner.
- API spend: none planned. Every model runs on the runner. A new sample for Track B would add
  OpenAlex downloads and a few dollars of judging for its gate top-up; its own plan prices it.
  *Amended 2026-12-05:* also a Springer Nature probe and, if it passes, Springer downloads, on a
  free key (the basic plan allows 500 requests a day, of at most 25 records each).

## Verification

- **Every commit:** pytest, mypy, ruff, lint-imports, vulture. The new packages (`embeddings`,
  `detection`, `evaluation`) enter the import layers between `pipelines` and `usages`;
  `tests/test_dvc_stages.py` and `tests/test_orchestration_jobs.py` cover the new stages and jobs.
- **The version of record:** the usages table and the gate's tables keep their DVC hashes through
  every step, checked against a snapshot as in step 8.
- **Blindness:** no step before I8 prints or stores a development target's change; none before
  I10 a held-out word's. Scorers run once, from a checkout that holds their pre-registration.
- **Statistics:** the agenda's simulations as unit tests (J's chance level by sample size, the
  rank rule's false alarms, the shuffle floor), and J from sums equal to J from pairs.
- **Runs:** on the runner only, each after a small trial.
