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

## Results (2026-11-30)

Run once, from the pre-registration `0580faf` (`audit_corpus`, `001c319`; the coverage counts,
`c21c109`, fetched on the runner on 2026-12-01 UTC). Tables in `data/processed/corpus_audit/`,
counts in `metrics/corpus_audit.json`.

**The bar: Track B gets a new sample.** 4 of the 10 development comparisons keep 500 usages in
both periods of the re-cut (the bar is 8). 20 of the 21 measurable held-out changes keep 50 (the
bar is 18), and all 22 held-out stable words.

| Comparison | Pool, early / late | Re-cut pool | Journal divergence | At home, early / late | Open access, early / late | Keeps its sample |
|---|---|---|---|---|---|---|
| attention-ai-2010 | 1,260 / 922 | 637 / 510 | 0.643 | 63% / 68% | 36% / 53% | yes |
| alignment-ai-2010 | 1,215 / 902 | 645 / 582 | 0.590 | 66% / 67% | 43% / 58% | yes |
| network-ai-1980 | 1,098 / 2,208 | 888 / 1,239 | 0.442 | 76% / 77% | 15% / 14% | yes |
| platform-communication-2000 | 508 / 1,292 | 331 / 639 | 0.624 | 50% / 44% | 29% / 39% | no |
| embedding-ai-2010 | 613 / 755 | 425 / 402 | 0.612 | 81% / 66% | 52% / 58% | no |
| attention-ai-1990 | 889 / 1,217 | 534 / 502 | 0.638 | 63% / 63% | 17% / 19% | yes |
| attention-psychology-2010 | 533 / 597 | 253 / 216 | 0.797 | 34% / 39% | 43% / 72% | no |
| component-ai-2010 | 632 / 656 | 289 / 342 | 0.720 | 59% / 60% | 37% / 60% | no |
| consciousness-philosophy-2010 | 621 / 640 | 388 / 413 | 0.647 | 56% / 46% | 33% / 64% | no |
| representation-ai-1980 | 1,020 / 672 | 577 / 128 | 0.836 | 69% / 76% | 19% / 38% | no |

**1. The journal mix.**
- **Usages are spread over very many journals.** A pool of 500 to 1,300 usages comes from 250 to
  750 journals, and the five largest hold 6% to 36% of it. So the regular samples (at most 10,000
  works a cell) hold a given journal in both periods only by luck: the re-cut keeps about half of
  each pool.
- **The divergence is mostly this spread, not a shift.** Two periods' journal mixes diverge by
  0.44 to 0.84 bits. But the two halves of one regular cell (its first five years against its last
  five) already diverge by 0.36 to 0.59 bits. Divergence between two small samples over hundreds of
  journals is high even with no shift, so its level says little; the comparison with the halves
  says the shift between decades is real but moderate.
- **No journal:** 2% to 9% of a pool in the 2000s to 2020s, 12% to 19% in the 1980s and 1990s.
- **Held-out comparisons** (wide windows): a median divergence of 0.80 bits.

**2. Field labels.**
- **The share at home is far from 100%:** 34% to 39% for *attention* in psychology, 44% to 50% for
  *platform* in communication, 56% to 81% in AI and philosophy. Psychology's journals are shared
  with cognitive psychology and neuroscience, so few have psychology as a home field alone.
- **It moves little between periods,** by 0 to 7 points, except *embedding* in AI (81% to 66%)
  and *consciousness* in philosophy (56% to 46%). No development comparison passes the flag of 15
  points; four held-out comparisons do.
- **The classifier's score:** a median of 0.94 to 0.99, with 25% to 44% of usages under 0.9 in
  most pools, and 57% to 62% in communication.

**3. Coverage** (OpenAlex's counts under the corpus's filters, the 11 fields added up):

| Decade | Works | With an abstract | Share |
|---|---|---|---|
| 1950s | 161,733 | 36,162 | 22% |
| 1960s | 329,061 | 91,262 | 28% |
| 1970s | 638,613 | 205,445 | 32% |
| 1980s | 1,031,145 | 397,242 | 39% |
| 1990s | 1,856,287 | 860,811 | 46% |
| 2000s | 4,270,862 | 2,502,932 | 59% |
| 2010s | 8,151,371 | 5,308,547 | 65% |
| 2020s | 8,322,478 | 6,447,568 | 78% |

- **Two of the largest publishers are almost absent.** Among each cell's ten largest publishers,
  OpenAlex holds an abstract for none of Springer Nature's works in any decade, and for none of
  Elsevier's before the 1990s; for 2% in the 1990s, none in the 2000s, 11% in the 2010s and 32% in
  the 2020s. Springer Science+Business Media has 0% to 3% until the 2010s and 18% in the 2020s.
  The corpus samples works with an abstract, so it holds almost nothing from these publishers.
  This is the withdrawal Kramer (2024) describes, measured in our fields.
- **Open access decides coverage.** In the 2010s and 2020s, 85% to 92% of open-access works have
  an abstract, against 55% to 60% of the others. In the pools, the open-access share rises by 15
  to 30 points from the 2010s to the 2020s.
- **Every held-out comparison passes the flag of 20 points** on the share of works with an
  abstract (a median difference of 35 points), since each sets old decades against recent ones.
  One development comparison does (*representation* in AI, the 1980s against the 2010s).

**4. Downloads against their regular cells.**
- **13 of the 16 downloads** diverge from their regular cell by more than the cell's two halves
  do, by small margins (for example 0.578 against 0.527 bits).
- **Downloads are less at home:** 35% to 72% of a download's works sit in home journals, against
  54% to 77% of the regular cell's. Works found by a word come more often from journals outside
  the field's core.
- A download shares 7 to 174 works with its regular cell.

**The bets.** Two of five held.
1. Held: 4 comparisons keep their sample (bet: 3 to 6).
2. Held: 20 of 21 held-out changes keep 50 (bet: at least 18).
3. Lost: usages with no journal are under 10% of the recent pools (bet: 10% to 30%); only the
   1980s and 1990s reach 12% to 19%.
4. Not shown: in AI the divergence is 0.59 to 0.72 from the 2010s to the 2020s, 0.64 from the
   1990s to the 2000s and 0.44 from the 1980s to the 1990s, on different words and pool sizes.
5. Lost: 13 of the 16 downloads diverge more than their cell's halves, not all.

**What follows.**
- **Track B gets a new sample,** planned on its own (`docs/inference_phase.md`).
- **A fixed list of journals is not enough.** OpenAlex holds no abstract for most of two large
  publishers, so a new sample drawn from OpenAlex alone would miss them again. Track B's plan must
  decide whether abstracts come from other sources too.
- **For both tracks:** the open-access share, the share at home and the share with no journal
  join the confound checks of I7, and a shifted journal mix is one of its distractors. The
  difference between downloads and regular cells is the reason to compare a downloaded target
  with controls carefully (I6, I7).
- **What the audit did not find:** a large shift in field labels between the periods of the
  development comparisons.

**Correction to the coverage result (2026-11-30, the same day).** The sentence above on the two
publishers reads the counts wrongly. The coverage counts list each cell's ten largest publishers,
once for all works and once for works with an abstract. A publisher missing from the second list
is not among the ten largest there; it does not have zero abstracts. Exact counts, asked from
OpenAlex for two fields (works with an abstract of all the publisher's works):

| Field, decade | Elsevier | Springer Nature | Springer Science+Business Media |
|---|---|---|---|
| AI, 1980s | 51 of 4,435 (1.1%) | 1 of 2,589 (0.0%) | 24 of 1,772 (1.4%) |
| AI, 1990s | 253 of 13,299 (1.9%) | 7 of 6,723 (0.1%) | 138 of 11,871 (1.2%) |
| AI, 2000s | 366 of 15,961 (2.3%) | 65 of 15,029 (0.4%) | 1,089 of 40,997 (2.7%) |
| AI, 2010s | 4,528 of 29,926 (15.1%) | 865 of 20,506 (4.2%) | 2,511 of 63,205 (4.0%) |
| AI, 2020s | 17,773 of 61,171 (29.1%) | 4,476 of 23,719 (18.9%) | 11,853 of 81,533 (14.5%) |
| Psychology, 1980s | 228 of 15,778 (1.4%) | 2 of 7,796 (0.0%) | 8 of 7,615 (0.1%) |
| Psychology, 1990s | 1,030 of 22,958 (4.5%) | 6 of 6,677 (0.1%) | 46 of 10,362 (0.4%) |
| Psychology, 2000s | 520 of 39,336 (1.3%) | 41 of 6,999 (0.6%) | 755 of 19,132 (3.9%) |
| Psychology, 2010s | 9,620 of 77,620 (12.4%) | 793 of 20,206 (3.9%) | 4,553 of 42,753 (10.6%) |
| Psychology, 2020s | 29,299 of 79,025 (37.1%) | 2,990 of 23,037 (13.0%) | 19,553 of 53,606 (36.5%) |

So these publishers are almost absent, not wholly absent: under 5% of their works have an abstract
through the 2000s, 4% to 15% in the 2010s and 13% to 37% in the 2020s, where all works reach 59%
to 78%. Together they publish 21% of AI's works of the 2010s (113,637 of 543,238). The conclusion
stands: the corpus holds very little from them, and their share of it rises in the 2020s.

## Other sources of abstracts (probe, 2026-11-30)

**The question.** Could Track B's new sample fill OpenAlex's gaps from other open sources?

**The probe** (`scripts/evidence/abstract_sources_probe.py`, `656a220`; counts in
`data/review/abstract_sources_probe.json`, `e939072`):
- It drew works that OpenAlex lists with no abstract: 10 per stratum, seed 20261415.
- The strata were four fields (AI, psychology, sociology, philosophy) and four decades (1980s,
  2000s, 2010s, 2020s), crossed with Elsevier, Springer Nature, Springer Science+Business Media
  and all publishers together. That makes 640 works.
- It asked Crossref, PubMed, Europe PMC and Semantic Scholar for each work's abstract by its DOI.
  A text of at least 200 characters counts as an abstract.
- No abstract's text was kept. Every source answered for all 594 works with a DOI; no request
  failed.

| Group | Works | With a DOI | An abstract in any source | Crossref | PubMed | Europe PMC | Semantic Scholar |
|---|---|---|---|---|---|---|---|
| All | 640 | 594 | 109 (17%) | 2 | 86 | 69 | 41 |
| Elsevier | 160 | 156 | 53 (33%) | 1 | 38 | 38 | 26 |
| Springer Nature | 160 | 155 | 7 (4%) | 0 | 7 | 2 | 0 |
| Springer Science+Business Media | 160 | 158 | 32 (20%) | 0 | 27 | 20 | 11 |
| All publishers | 160 | 125 | 17 (11%) | 1 | 14 | 9 | 4 |
| 1980s | 160 | 145 | 12 (8%) | 0 | 11 | 4 | 1 |
| 2000s | 160 | 141 | 34 (21%) | 2 | 29 | 22 | 4 |
| 2010s | 160 | 151 | 29 (18%) | 0 | 21 | 20 | 10 |
| 2020s | 160 | 157 | 34 (21%) | 0 | 25 | 23 | 26 |
| AI | 160 | 147 | 20 (13%) | 0 | 13 | 4 | 9 |
| Philosophy | 160 | 151 | 23 (14%) | 0 | 20 | 17 | 8 |
| Psychology | 160 | 151 | 38 (24%) | 0 | 33 | 31 | 13 |
| Sociology | 160 | 145 | 28 (18%) | 2 | 20 | 17 | 11 |

The strata are of equal size, so the rows are not weighted by how many works each stratum holds.
The row for all publishers is the nearest to the corpus's own population: 11%.

**What it shows.**
- **The other sources fill about one gap in six,** and unevenly. Most of what they hold comes
  from PubMed and Europe PMC, which index biomedical and psychological journals. Psychology gets
  back 24% of its missing abstracts and AI 13%. The 1980s get back 8%.
- **Crossref holds almost none (2 of 594).** That is expected: OpenAlex already takes Crossref's
  abstracts, so a work missing from OpenAlex is usually missing from Crossref too.
- **Springer Nature stays almost absent (7 of 160).** Elsevier gets back a third, most of it
  through PubMed.
- **Semantic Scholar** holds 1 of 145 works of the 1980s and 26 of 157 of the 2020s.

**What the probe cannot show.** It asked by DOI only (46 works had none). It did not ask arXiv,
CORE or the publishers' own pages. It did not check that a text of 200 characters is the work's
own abstract.

**What follows for Track B's sample** (a proposal for its own plan; nothing is decided here).
- Filling the gaps would add a new shift of its own. The abstracts it recovers come mostly from
  journals PubMed indexes, and more often in recent decades. So the recovered works would change
  the journal mix between periods, which is the confound Track B exists to remove.
- **The proposal: hold the mix fixed by the choice of journals, not by repairing coverage.**
  Track B's list of journals per field would take only journals whose works have an abstract in
  OpenAlex at a share above a floor in both periods of a comparison. Then the sample is drawn from
  those journals' works with an abstract, the same way for targets and controls.
- The cost is coverage: the large publishers that OpenAlex lacks stay out of both tracks. Track B
  then answers a narrower question (change within a fixed set of journals) more cleanly. Its plan
  must state that.

## Track B's sources (the author's decision, 2026-12-05)

**Why the two publishers' abstracts are missing.** They are free to read on the publishers' pages,
but the publishers do not release them as open data. Springer Nature deposits abstracts in
Crossref only for its open-access articles, and in November 2022 OpenAlex removed the abstracts of
its closed articles. Elsevier deposits none in Crossref, and in November 2024 it appears to have
had the abstracts of its closed articles removed from OpenAlex, which until then held an abstract
for 82% of its articles (Kramer 2024). Copying them from the publishers' pages would break the
publishers' terms; both offer APIs for text and data mining instead.

**The routes checked** (from the publishers' documentation; nothing was fetched):
- **Springer Nature's Meta API.** A free key; it returns abstracts. The basic plan allows 100
  requests a minute and 500 a day, of at most 25 records each. Its terms allow personal,
  non-commercial use, within the limits, and no redistribution. Not known: whether the basic plan
  returns the abstracts of closed articles.
- **Elsevier's APIs.** A free key for non-commercial use, but full access only for researchers
  at institutions that subscribe to the product; other access is decided case by case.
- **Scopus and Web of Science** hold both publishers' abstracts, but they need an institution's
  subscription, and others could not rebuild the sample.

**The decision.** The proposal above: Track B's journals are chosen by a floor on OpenAlex's
coverage in both periods of a comparison, and no gaps are filled from other sources. Springer
Nature's journals are added through its own API only if a probe shows that it returns the
abstracts of closed articles evenly across decades. Elsevier's journals stay out unless an
entitled route is found. The floor's value, the probe and its bar are fixed in Track B's own plan
before the probe runs (`docs/inference_phase.md`, amendment of 2026-12-05).

Sources: Springer Nature, "Managing rate limits" and "Pagination and limits"
(https://dev.springernature.com/docs/rate-limit-details/rate-limits,
https://dev.springernature.com/docs/advanced-querying/pagination-limits) and "Additional terms for
API users" (https://datasolutions.springernature.com/terms-conditions/); Elsevier, "Text and data
mining" (https://www.elsevier.com/about/policies/text-and-data-mining) and its developer portal
(https://dev.elsevier.com/about.html). Checked on 2026-12-05 through a web search's summaries of
these pages, not read in full (the rate-limit page did not render without a browser); the probe
confirms what matters before anything depends on it.

