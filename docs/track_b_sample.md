# Track B's sample (inference phase, between I1 and I8)

*Approved by the author on 2026-12-05. Its rules, bars and bets are fixed here
before any count it uses is fetched. Results are appended below, never edited in. The plan of
record is `docs/inference_phase.md`.*

## Why

- **The audit's bar failed** (`docs/corpus_audit.md`, "Results"). The current corpus cannot be
  re-cut, so Track B gets a new sample.
- **The author's decision on sources** (`docs/corpus_audit.md`, "Track B's sources"):
  - journals chosen by a floor on OpenAlex's abstract coverage in both periods;
  - Springer Nature added through its own API only if a probe passes;
  - Elsevier left out;
  - no gaps filled from other sources.
- **What Track B fixes that Track A cannot:**
  - the journal mix shifting between periods;
  - targets and controls being sampled differently (word downloads against regular samples);
  - coverage differing between publishers.

## The design

- **One fixed list of journals per comparison and field.**
- **One set of works:** every work with an abstract in those journals, in the compared years.
- **Targets and controls take their usages from the same works.**
- **The same share from each journal in both periods, and from each year within a journal,** so
  neither the journal mix nor the years can shift between the periods.

## Steps

1. **Per-journal coverage** (`fetch-journal-coverage`, run by hand like `fetch-coverage-counts`).
   - What it counts: OpenAlex's research articles, and those with an abstract, per year, for every
     journal in each comparison's fields and periods.
   - How: group-by requests under the corpus's own filters.
   - Budget: the request count is estimated and printed before the run, and kept inside the daily
     budget.
   - Records: registered with `dvc add`. Held-out comparisons appear by sealed id only.
2. **The lists.** A journal enters a comparison's list when all three hold:
   - at least a quarter of its research articles in each period carry the comparison's field in
     OpenAlex (the audit's home-field rule, counted from OpenAlex rather than from the regular
     samples, so a journal the samples happened to miss can still qualify);
   - it has at least 20 research articles with an abstract in each period;
   - in each period, at least F of its research articles have an abstract.
3. **The floor F** is the highest of 0.9, 0.8, 0.7 and 0.6 at which the list can supply the
   comparison's n usages per period.
   - Supply is estimated as the list's works with an abstract times the word's usages per work in
     Track A's regular pool for that field and decade. These are counts only, never a vector.
   - Where no floor supplies n, F is 0.6, and n is what the list supplies, if that is at least 50.
   - Below 50, the comparison is not measurable by Track B, and Track A still measures it.
4. **The Springer probe** (it needs the author's own key in `.env`).
   - Sample: 20 Springer Nature journals (seed 20261418) that have the comparison's field as a home
     field and at least 20 research articles in each period, in up to four decades each.
   - Requests: one Meta API page (25 records) per sampled journal and year, at most 400 requests.
     The basic plan allows 500 a day.
   - What is kept: counts only, no text. Records, records with an abstract of at least 200
     characters, and the open-access flag.
   - **It passes** if closed articles have an abstract at a share of at least F in every sampled
     decade, and that share is within 10 points of the open-access articles' share in each decade.
   - If it passes: Springer journals enter the lists by the same rules, with coverage from the API,
     and take all their years from the API.
5. **The download.** Before it starts, the author is asked, with its request count and size.
   - What: every work with an abstract in the listed journals and years, capped at 200 works per
     journal and year by a seeded draw.
   - How: OpenAlex through step 8's path (`download-abstracts --plan`, with a plan file in
     `curated/download_plans/`), as a new source. Springer journals need a new fetcher for the
     Meta API.
6. **Cleaning and the junk gate.** Stages 2 to 7 as for step 8's downloads:
   - the regular corpus's decisions applied;
   - the junk gate's top-up, whose judging is priced and asked before it is spent;
   - the damage flags.
7. **The sample.**
   - Each period draws n usages of the target with equal shares per journal and, within a journal,
     per year, as far as a journal-year holds them. The remainder is spread over the journals in
     order of their key (seeded).
   - The controls are drawn by the same rule from the same works. Their candidates and eligibility
     follow I4 to I6's rules, applied to Track B's own usages.
8. **Vectors:** `encode_usages` on the new samples.

**Order:**
- Steps 1 to 4 read metadata only and run now.
- Steps 5 to 8 wait for I6's control rules, so Track B's controls follow Track A's rules. They must
  finish before I8.
- Held-out comparisons are drawn only after the confirmation plan's commit, as `draw_samples`
  requires, under sealed ids.

## Sample size

Track B uses Track A's n for each comparison: 500 per period for the development comparisons, and
the held-out comparison's n. So the two tracks differ only in sample and measure. Where the list
supplies less (step 3), I7's power table says what that n can show.

## What Track B then answers

Change within a fixed set of journals whose abstracts are evenly available, with targets and
controls drawn from the same works. It is not each field's whole literature:
- Elsevier's journals are absent, and so are Springer's unless the probe passes.
- **Journals founded after the early period are absent by construction.** New venues are often
  where a new sense first appears, so Track B can miss a change that new journals carry. Track A
  can see it. Where the tracks disagree, this is one of the explanations to check.

## What this plan cannot fix

- **Which articles of a journal have an abstract can still change over time,** as open access grows
  inside a journal. The floor limits this but does not remove it.
- **The home-field rule inherits OpenAlex's topic classifier,** whose labels are noisy (the audit's
  field-label results).

## Bets (Claude's, before any count)

1. At least 6 of the 10 development comparisons are measurable by Track B at n = 500 (0.6).
2. The comparisons over the 1980s and 1990s (*network*, *attention* and *representation* in AI)
   reach a lower F than the comparisons from the 2010s to the 2020s (0.7).
3. The Springer probe passes, so the basic plan returns the abstracts of closed articles (0.5).
4. Fewer than half of the 21 measurable held-out changes are measurable by Track B at the floor of
   50, since they reach back to decades where 22% to 39% of works have an abstract (0.6).

## Cost and time

- **Steps 1 and 4:** free. A few thousand OpenAlex requests (estimated before the run) and at most
  400 Springer requests.
- **Step 5:** depends on the lists. It is priced in requests and disk before the author's yes.
- **Step 6:** hours on the runner, and a few dollars of judging, asked before.
- **Steps 7 and 8:** minutes.
