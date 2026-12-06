# The measures on the benchmark (inference step I3)

*Pre-registered on 2026-12-05, before any of its code is written or run. Results are appended below,
never edited in. The plan is `docs/inference_phase.md`; this document holds its pre-registrations 2
and 3.*

## Why

J was chosen in round U because it falls to chance when DWUG EN's periods are shuffled, while APD
keeps most of its agreement with human graded change (`docs/decision_agenda.md`, step 6). No
published work evaluates J (`docs/review_inference_literature_2026-11-30.md`, Q1). Before J reads
any word of the corpus, this step checks it on material with known answers:

1. **The benchmark** (pre-registration 2). How J, APD, the distance between mean vectors and spread
   agree with human graded change on DWUG EN 3.0.0, with intervals, shuffled periods and small
   samples. With 46 words it cannot rank measures (the agenda's note of 2026-11-30), so it is a
   sanity check, not a bar.
2. **Planted changes** (pre-registration 3). Whether J detects a change in sense shares built from
   DWUG's human sense clusters, how often at 50 usages per period, and whether it stays flat when
   only the spread changes. This part holds the step's bar, the stopping rule.

## What it reads

- **DWUG EN 3.0.0** (`data/external/dwug_en_3.0.0`): the usages with their period (grouping 1,
  1810–1860; grouping 2, 1960–2010), the human sense clusters (`clusters/opt`), the judgments, and
  the graded change (`change_graded` in `stats/opt/stats_groupings.csv`).
- **DWUG EN 2.0.1,** only for the code check against round U.
- **The benchmarks' vector store** (step I2): XL-LEXEME vectors for all 9,107 usages, which the two
  versions share.
- No corpus data.

**Read before this document,** structure only: the column names; the usages per word and period
(161 to 200 a word; 42 words hold 100 in each period, and the smallest period holds 61); the counts
of each judgment value; the usages in no cluster (272 of 9,107); and the number of eligible planted
cases below, counted from cluster sizes. No change score and no measure on 3.0.0.

## Definitions

Distances are cosine distances between unit vectors, computed from sums of vectors where possible.

- **Spread** of a period: the mean distance over its distinct pairs of usages.
- **APD:** the mean distance over pairs of usages across the two periods.
- **J:** APD less the mean of the two periods' spreads.
- **PRT:** the distance between the two periods' mean vectors.
- **Spread level:** the mean of the two spreads. **Spread change:** the late spread less the early
  one; its absolute value where it is set against graded change.
- **Track B's candidates,** in first versions (`docs/inference_phase.md`, "The two tracks"; I7 may
  refine them before any corpus word is read):
  - **energy:** the energy distance with plain (Euclidean) distances between the unit vectors;
  - **novelty:** the late usages' mean distance to their nearest early usage, less the early usages'
    mean distance to their nearest other early usage;
  - **sense shares:** both periods' usages clustered once, together (scikit-learn's spectral
    clustering on the similarities clipped at 0, with 2 to 8 clusters chosen by the largest
    eigengap), then the Jensen-Shannon divergence (base 2) between the two periods' cluster shares.
- **The shuffle test** of a measure: the period labels permuted 1,000 times, keeping the period
  sizes (for sense shares, the clusters stay fixed). It is one-sided, since a larger value means
  more change: p = (exceedances + 1) / 1,001. **Detected** means p at or under 0.05.

## Part 1: the benchmark (pre-registration 2)

**What it computes,** for each of the eight measures (J, APD, PRT, spread level, spread change and
the three candidates) against `change_graded` of 3.0.0, over the 46 words:

1. **Full samples,** every usage of each period. Spearman's ρ, with a BCa 95% interval from 10,000
   resamples of words (`scipy.stats.bootstrap`), and the lowest and the highest ρ when one word is
   left out.
2. **Shuffled periods.** Each word's usages are reassigned at random to two periods of the original
   sizes, 200 times. The median ρ, and the share of the full-sample ρ it keeps.
3. **Small samples.** n = 50 and n = 100 usages drawn from each period without replacement (all of a
   period's usages where it holds fewer), 200 times. The median ρ, with its 5th and 95th
   percentiles.
4. **A frequency baseline:** the absolute log ratio of the word's frequency per million tokens
   between the two periods' corpora. DWUG holds no frequencies, so this needs SemEval-2020 Task 1's
   English corpus (`semeval2020_ulscd_eng.zip`, 60.7 MB, from the IMS Stuttgart site), asked of the
   author before it is fetched. Without it, the baseline is not computed and its bet is void.

**The code check, first.** On 2.0.1 with all usages, J, APD and PRT reproduce round U's ρ (0.539,
0.864 and 0.650) within 0.001. If they do not, the run stops and the code is fixed before any number
of 3.0.0 is read.

**No bar.** Nothing stops on the benchmark's results.

**Bets (Claude's, before any measure on 3.0.0), with the odds given:**

1. APD has the highest full-sample ρ of the eight measures (0.75).
2. J's full-sample ρ is between 0.40 and 0.65 (0.65). Only the judgments changed between the
   versions, so the gold ranks should move little.
3. J's interval excludes 0 (0.85).
4. With the periods shuffled, APD keeps at least 85% of its ρ, and J's median ρ lies between −0.2
   and 0.2 (0.85).
5. PRT keeps at least 70% of its ρ with the periods shuffled (0.8).
6. Spread level reaches a ρ of at least 0.6 (0.7): variety of uses alone tracks graded change on
   DWUG.
7. At n = 50, J's median ρ is within 0.10 of its full-sample ρ (0.65).
8. The frequency baseline's |ρ| is under 0.35 (0.7).

## Part 2: planted changes (pre-registration 3)

**The idea.** Two artificial periods are drawn from one word's usages, and one human sense
cluster's share is made higher in the second. Both artificial periods take the same number of
usages from each real period, so the real change between 1810–1860 and 1960–2010 cannot leak in.
The planted shift in sense shares is the only difference between them.

**The construction,** for a word, with n = 50 usages per artificial period and a share s of 0, 0.1,
0.2, 0.3 or 0.5:

- **The pool:** the word's usages that are in a cluster (cluster −1, DWUG's noise, is left out). A
  cluster's natural share p is its share of the pool.
- **A rise** (one sense gains at the expense of all the others). Cluster c takes round(p_A × n)
  usages of period A and round(p_B × n) of period B, with p_A = max(0, p − s/2) and p_B = p_A + s;
  if p_B would pass 1, then p_B = 1 and p_A = 1 − s. When p_A is 0, the sense arrives.
- **A replacement** (one sense gains at the expense of one other). Cluster c rises as above while
  cluster d falls by the same share: d_B = max(0, p_d − s/2) and d_A = d_B + s. The other clusters
  keep the same share in both periods.
- **Real periods matched.** A planted cluster's usages are drawn from the two real periods in
  proportion to the cluster's own counts there. The rest of each artificial period is drawn from
  the other clusters, so that A and B hold the same number of usages from each real period, as
  close to 25 and 25 as the planted usages allow. Every draw is without replacement, and A and B
  never share a usage.
- **Eligible cases:** a (word, c) for a rise, or an ordered (word, c, d) for a replacement, whose
  draw is possible at s = 0.5. The same cases serve every share. A count from cluster sizes, made
  before this document, found 21 rises over 14 words and 12 replacements (6 pairs, each way) over 4
  words. The run's own count is the one used.
- **At s = 0** A and B are drawn the same way from the same pools, so the shuffle test's false alarms
  should sit near 5%.
- **Closely or distantly related.** A rise's relatedness is the mean human judgment (1 to 4; "cannot
  decide" left out; each pair averaged over its annotators first) between usages of c and usages of
  the other clusters. A replacement's is between c and d. The cases are split at the median into a
  closer half and a more distant half. A case with fewer than 10 judged pairs is left out of this
  split only.

**The spread-only case.** For every word, A and B are drawn as at s = 0 from the whole pool. Each of
B's vectors then gets isotropic Gaussian noise and is normalised again. The noise's scale is set
for each word, by bisection on its whole pool, so that the spread rises by 0.05, or by 0.10. J
should stay near its false-alarm rate, and spread change should rise.

**Repeats.** 200 draws for each case, share and design, with seed 20261417; a draw's key hashes the
case, the share and the repeat. Each draw gets the eight measures and their shuffle tests. Beside
them goes the rank test of the planted J against the J at s = 0 of the other words' rise cases at
the same repeat, the form I7 will use: p = (1 + those at or above it) / (those + 1).

**Reported:** detection rates by design, share and relatedness half, with Wilson 95% intervals; each
measure's mean by share; the same for the two grades of the spread-only case.

**The code check, first.** At s = 0, J's shuffle test fires in 3% to 7% of the rise draws, pooled
over the cases. Outside that range the run stops and the code is fixed.

**The stopping rule (the step's bar).** If J's shuffle test detects the rises at s = 0.5 in fewer than
90% of draws, pooled over the cases, at n = 50, I3 stops and the plan is made again.

**A deviation from the plan** (*approved by the author on 2026-12-05*). The plan applies the
stopping rule at 100 usages per period. That cannot be drawn: two artificial periods of 100 usages
need 200 usages, the whole pool of 42 of the 46 words, and leave nothing to move between them. So
the rule applies at 50 usages, where detection is harder, which makes the bar stricter, not looser.
100 usages enter I3 only through the benchmark's small samples of real periods, and I7 measures
power at 100 to 500 usages on the corpus. Planted power at 100 is not reported.

**Bets (Claude's, before any draw), with the odds given:**

1. The stopping rule passes, with J detecting the rises at s = 0.5 in at least 99% of draws (0.9).
2. At s = 0.2, J detects the rises in at least 75% of draws (0.65).
3. At s = 0.1, in 10% to 50% of draws (0.6).
4. The closer half is detected less often than the more distant half, at s = 0.1 and at s = 0.2
   (0.8).
5. J's mean rises with s in every rise case (0.9).
6. J grows with the square of the share: the square root of J's mean at s = 0.5 is 3.5 to 6.5 times
   that at s = 0.1, pooled over the rise cases (0.7).
7. Replacements are detected at least as often as rises at s = 0.1 and at s = 0.2 (0.6); with 4
   words, this says little.
8. In the spread-only case, J detects the rise of 0.05 in at most 15% of draws and the rise of 0.10
   in at most 50% (0.65), and spread change detects the rise of 0.10 more often than J does (0.85).
9. The code check passes (0.95).

## What this step cannot show

- **DWUG EN is not our corpus.** It is historical English from two periods 150 years apart, not
  research abstracts.
- **Planted changes reweight usages that already exist.** They test whether J sees a shift in sense
  shares of a given size, not whether the corpus's changes look like these.
- **The clusters are DWUG's,** built by an algorithm from human judgments, with their own errors.
- **Few cases:** 21 rises over 14 words and 12 replacements over 4 words.
- **J cannot be exactly flat in the spread-only case.** With unit vectors, a wider period also has a
  shorter mean vector, which J sees.
- **No planted change at 100 usages** (the deviation above).

## Code and runs

- `src/interpretant/detection/contextual.py` (the measures) and `detection/significance.py` (the
  shuffle test, the rank test, the BCa interval and the false discovery corrections).
- `src/interpretant/evaluation/`: the DWUG loaders (moved from `drift/pairs.py`) with the clusters
  and the judgments; the planted draws; the metrics.
- The catalog's `dwug_en` points at 3.0.0, and 2.0.1 keeps an entry of its own for the code check.
  `encode_benchmarks` reruns and must come out byte-identical, since the vectors are keyed by DWUG's
  identifiers, which did not change.
- A stage for each part, writing tables under `data/processed/` and `metrics/benchmark_measures.json`
  and `metrics/planted_changes.json`. They run once, on the runner, after a small trial, from a
  checkout that holds this document and the code. CPU only, minutes to an hour. The results are
  appended here.

*Noted 2026-12-05, with the code and before any run (Claude):* how the code reads the points above
that the text leaves open. None changes a measure, a bet or a bar.
- **The vectors.** The benchmarks' store keeps vectors under the folder of the release they were
  encoded from (`dwug_en_2.0.1`), not under DWUG's identifiers alone. So `dwug_en` stays at 2.0.1,
  a new entry `dwug_en_3` names 3.0.0, and 3.0.0's usages take 2.0.1's stored vectors once every
  usage's identifier, context and target span is checked identical (the run stops otherwise).
  Nothing is encoded again, so `encode_benchmarks` does not rerun.
- **The runs.** The stages `score_benchmark` and `plant_benchmark_changes` run through
  `interpretant submit command` with `dvc repro --single-item`, as I2's stages did. They are not
  runner jobs of their own: each takes minutes. The trial uses `--repeats` and `--trial-folder`.
- **The code checks raise before anything is written.** Part 1's runs before any measure of 3.0.0
  is computed. Part 2's runs after the draws, before the table and the summary exist.
- **PRT** uses the vectors as stored, as round U did, except in the spread-only case. There both
  periods are normalised to unit length, since B's noise is added to unit vectors.
- **Sense clusters** are fitted once on each draw's pooled usages and kept through its shuffles.
  For the shuffled periods of part 1, they are fitted once per word.
- **Novelty** reads the late period as the new one. **Spread change** is the late spread less the
  early one; part 1 sets its absolute value against graded change.
- **Planted counts** use Python's `round` (halves to even), as the count before this document did.
- **The relatedness halves** are split within each design. A case exactly at the median (with an
  odd count) is in neither half.
- **The rank test's controls** are the share-0 draws of the other words' rises at the same repeat
  index.
- **The frequency baseline.** A word that one corpus never holds is left out and listed. DWUG words
  outside SemEval's 37 targets are counted by bare lemma, and listed.
- **Degenerate data.** A resample where a measure is constant stops the BCa interval, since
  scipy's `ConstantInputWarning` is a `DegenerateDataWarning` (the agenda's rule).
- **Not built:** the false discovery corrections, which no part of I3 uses; they come with the
  screening that does.

*Noted 2026-12-05, after the trials and before the runs (Claude):* two corrections to the code,
neither touching a measure, a bet or a bar.
- **Spread change** entered part 1's correlations with its sign, though the note above sets its
  absolute value against graded change. Fixed; found by reading the code, not from any result.
- **Speed.** The planting trial ran about 4 draws a second on the runner, since the numerical
  libraries' thread pools contend over many small matrices (one draw took about 265 ms against 41
  ms on one thread). Both stages now run on one thread per process, and the planting stage draws
  its cases in a pool of processes (`--workers`, by default the CPUs less two). Every draw has its
  own seed, so the number of workers changes no result (tested). The trial was cancelled through
  Prefect, and its partial output was not read; part 1's trial passed its code check.
