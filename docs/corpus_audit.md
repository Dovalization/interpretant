# The corpus audit (inference step I1)

*Pre-registered on 2026-11-30, before any of its code runs. Results are appended below, never
edited in. The plan is `docs/inference_phase.md`.*

## Why

The literature review of 2026-11-30 (`docs/review_inference_literature_2026-11-30.md`, Q4) points
at weaknesses in how the corpus was collected. None of them is measured on our own data yet:

- **The mix of journals in a cell can shift between periods.** Which abstracts OpenAlex holds
  depends on the publisher, on open access and on the snapshot's date (Kramer 2024; Culbert et al.
  2025; Dehdarirad and Thomas 2024). Journals that split or start can shape a word's series
  (Zichert and Wuthrich 2024).
- **Field labels are a classifier's output.** OpenAlex's topic classifier scores 0.53 top-1 at its
  finest level (Li et al. 2024). Accuracy at our field level is not measured anywhere.
- **Targets and controls are sampled differently.** Six development targets come from word
  downloads; their controls will come from the regular samples.

The audit measures these, and its result sizes Track B: a re-cut of the current corpus, or a new
sample drawn by redesigned rules.

## What it reads

Metadata and counts only. No vector, no distance, no text.

- The OpenAlex record stored for every work: its source (journal, with ISSN-L), the source's
  publisher, open access, type, year, and the primary topic with the classifier's score.
- The usages table, the junk exclusions and the OCR-heavy flags, to count each comparison's pool
  as `count_usage_pools` does.
- The comparisons, development and held-out. A held-out comparison appears by its sealed id, and
  only its counts are written.
- OpenAlex's own counts of works, fetched by hand (below).

## Definitions

- **A journal** is a work's source: its ISSN-L, or its source name when it has no ISSN-L. A work
  with no source has no journal.
- **A journal is present in a period** when the regular samples of that period's cells hold at
  least one kept work from it. For a comparison over all fields, the cells are every field's.
- **A journal's home fields** are the fields that at least a quarter of its kept works in the
  regular samples list. A work is **at home** when its journal has its cell's field among them.
- **A period's pool** is the comparison's pool in that period: drawn usages in kept abstracts of
  the word's source, less the junk exclusions and the OCR-heavy usages.

## What it measures

1. **Journal mix, for each comparison.**
   - Each period's pool by journal: the number of journals, the share of usages with no journal,
     the share of the five largest journals.
   - The Jensen-Shannon divergence (base 2) between the two periods' journal mixes.
   - **The re-cut pool:** each period's usages from journals present in both periods.
   - The same by publisher, and the share of usages from open-access works.
2. **Field labels, for each comparison's cells.**
   - The share of the pool's usages (with a journal) that are at home, in each period, and its
     difference between the periods.
   - The classifier's score on the primary topic: its median, and the share under 0.9.
3. **Coverage, for each field and decade** (OpenAlex's counts under the corpus's own filters):
   works in all, works with an abstract, and both by publisher (the ten largest) and by open
   access.
4. **Targets against controls, for each downloaded target's cells.** The download against the
   regular cell: the spread of years inside the decade, the divergence of the journal mixes, the
   share at home, the document types, and the works they share.

## The bar that sizes Track B

Fixed here, before any count is made.

- **Development.** A comparison keeps its sample when its re-cut pool holds at least 500 usages in
  both periods.
- **Held-out.** A held-out comparison's n is its smaller pool, so a re-cut always shortens it. A
  measurable held-out change keeps its sample when its re-cut pool holds at least 50 usages in
  both periods, the held-out floor. (The plan's draft said "keeps its n"; this is the reading that
  can be met.)
- **Track B re-cuts the current corpus** if at least 8 of the 10 development comparisons and at
  least 18 of the 21 measurable held-out changes keep their sample. **Otherwise Track B gets a new
  sample**, planned on its own.

Reported with no bar, and flagged for the author when crossed:
- a difference of more than 15 points between the two periods' shares at home;
- a difference of more than 20 points between the two periods' shares of works with an abstract;
- a divergence between a download and its regular cell above the divergence between that
  regular cell's two halves by year.

## What the audit cannot show

- It cannot tell whether a work's field label is right, only whether it sits in a journal that
  usually carries that field. A blind reading by the author is added only if the share at home and
  the classifier's score disagree.
- Journals are a coarse stand-in for communities. A journal can change what it publishes.
- OpenAlex's counts are today's, not those of the day the corpus was sampled.

## Code and runs

- `src/interpretant/review/corpus_audit.py` (the measures), a pipeline and a stage `audit_corpus`,
  writing a table, a page and `metrics/corpus_audit.json` (held-out comparisons by sealed id).
- `interpretant fetch-coverage-counts`, by hand like `fetch-word-totals`: a few hundred counting
  requests to OpenAlex, registered with `dvc add`.
- The stage runs once the bar above is committed. Its results are appended here.

## Bets (Claude's, before any count)

1. **The bar fails:** between 3 and 6 of the 10 development comparisons keep 500 usages in both
   periods of the re-cut. The comparisons with pools under 700 lose theirs.
2. At least 18 of the 21 measurable held-out changes keep 50 usages in both periods.
3. Between 10% and 30% of pooled usages have no journal, more in the oldest decades.
4. The journal mix diverges more between the 2010s and the 2020s than between earlier pairs of
   decades in the same field.
5. Every download diverges from its regular cell by more than the cell's two halves do.
