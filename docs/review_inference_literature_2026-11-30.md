# Literature review for the inference plan: lexical semantic change in research abstracts

This report collects the verified findings of a literature search done to plan the inference phase.
It covers six questions: methods, confounds, statistics, similar studies, sense-level methods, and
domain shift with critiques of the field. Every finding was checked by an independent reader. All
were confirmed or corrected; none was refuted or left unverified. Where a source was read by
abstract only, the text says so.

## Reading notes (2026-11-30)

- **How it was made.** Six research agents searched and read the sources, one per question. A
  second agent per question opened every source again and checked each claim: 43 findings were
  confirmed, 40 corrected and none refuted. One agent wrote this report from the checked findings.
  "The plan" in the text is the design of `docs/decision_agenda.md`, steps 5 to 7.
- **One recommendation is not adopted as written** (the author, with Claude's reading). The report
  advises stating the held-out pass rule as a partial-conjunction test (Dror et al. 2017). That
  test is for claims about how many screened words changed. The pass rule is about the method's
  two error rates on words whose status is documented, so counts with Wilson intervals stay. The
  partial-conjunction test applies if a claim is ever made about how many screened words changed.
- **What it led to:** `docs/inference_phase.md`.

## Summary

1. **APD mostly measures spread, and now there is direct published evidence.** With XL-LEXEME on
   109,940 uses of "schizophrenia", yearly APD and within-year spread correlated at r = .995. Spread
   predicted APD with R2 = .99, while hand-calibrated sense shares stayed stable (Baes and Haslam
   2026). This supports replacing APD with J.
2. **No paper tests J itself.** No study evaluates cross-period distance minus within-period
   distance, energy distance or linear-kernel MMD on DWUG EN, SemEval-2020 or the LSCD benchmark.
   The closest are Swap and Predict, which subtracts a distance after mixing usages (Aida and
   Bollegala 2023), and a test comparing within-period and cross-period blocks of the similarity
   matrix (Aida et al. 2026). The project must validate J itself.
3. **Mean-shift measures follow frequency.** The uncorrected mean-shift measure PRT tracked term
   frequency (Baes and Haslam 2026). A Hotelling T2 on scientific abstracts correlated with
   frequency growth at 0.65 to 0.69 (Liu, Gerdes and Deltorn 2026). J is a mean-shift measure, so it
   must be checked against frequency.
4. **J cannot see spread-only change.** A linear-kernel mean-embedding difference is blind to
   broadening around a fixed mean (our inference from the math, framed by Song and Chen 2021). An
   XL-LEXEME change score detected planted broadening for only 2 of 6 psychology terms (Baes et al.
   2025, LSC-Eval). Pre-register J as a location test and plant broadening as its own case.
5. **XL-LEXEME is still the right English encoder.** No newer encoder beats it on DWUG EN graded
   change (APD .79; CALE variants .66 to .73, not significantly different) (Lietard and Loiseau
   2026). XL-DURel is a candidate for pair scores in the sense stage (Yadav and Schlechtweg 2025).
   LLM judges match it only at 70B scale with optimised prompts (Zamora-Reina et al. 2025, abstract
   only).
6. **Benchmark correlations cannot separate methods.** With 37 English targets, rho = 0.5 has a 95%
   interval of [0.21, 0.71] (Phan-Tat et al. 2026). No method comparison was significant (Aida and
   Bollegala 2024). Calibrate on the denser DWUG V2 or V3, where German clusters reach median ARI
   0.81 against sense labels (Schlechtweg et al. 2024).
7. **Power at small n is the main unknown.** Downsampling SemEval corpora cut model performance by
   67% on average (Ehrenworth and Keith 2023, abstract only). Kernel test power falls with dimension
   while estimation error does not (Ramdas et al. 2015). Run a power simulation before fixing the
   pass rule.
8. **Screening over a vocabulary gives many false hits.** Known changes ranked at best 351 and 3,405
   when whole vocabularies were scored. Frequency scaling helped most, part-of-speech matching added
   little, and permutation tests alone sometimes rejected true changes (Umarova, Lee and Kim 2025).
9. **The pass rule is a partial-conjunction claim.** Counting significant words overstates true
   effects (probability 0.963 with 100 true nulls) (Dror et al. 2017). Use Bonferroni or Holm
   partial conjunction for the held-out claim, BY or Holm under dependence, and BH only for
   screening.
10. **The corpus itself carries confounds.** OpenAlex abstract coverage depends on publisher and
    snapshot date (Kramer 2024; Culbert et al. 2025; Dehdarirad and Thomas 2024). About 12% of
    abstracts have integrity issues (Kim, Holst and Ginis 2026, abstract only). Field labels come
    from a classifier with 0.53 top-1 topic accuracy (Li et al. 2024). OCR breaks sentence
    segmentation (van Strien et al. 2020).
11. **Planted changes must be graded and realistic.** Unrelated replacements are the easiest change
    to detect (Periti et al. 2024). Pseudowords inflate detectability (Schlechtweg and Schulte im
    Walde 2020). Contextual BERT missed a planted word-form swap (Hoeken et al. 2023).
12. **The sense stage needs different tools than planned.** Spectral clustering and WSBM beat
    correlation clustering on sense induction (Schlechtweg et al. 2025). Adjusted counting does not
    beat plain counting with three or more classes (Schumacher et al. 2025). Bootstrap intervals for
    quantifiers undercover (Moreo and Salvati 2025).

## Q1. State of the art in contextual detection, 2024 to 2026

### Key findings

- **APD tracks spread.** On US news 1985-2025, yearly APD and within-year spread (Breadth)
  correlated at r = .995; Breadth predicted APD with beta .576 [.560, .592], R2 = .99, and survived
  a cap of 500 sentences per year. PRT followed frequency: its year trend lost significance with a
  frequency control (p = .595), and its Breadth coefficient fell from .095 to .038. Sense shares
  were stable (Baes and Haslam 2026).
- **Within-versus-cross block test.** Modelling the four blocks of the human similarity matrix as
  Polya draws gave 76.1% accuracy on DWUG EN (baseline 54.3%) and on SemEval-2020 English (best
  shared-task system 73.0%). It fell below baseline on RefWUG and ChiWUG. It used human ratings
  only. Because the four blocks are free, a spread change alone also counts as change (Aida et al.
  2026).
- **Swap and Predict.** Subtracting the distance left after swapping usages between periods reached
  Spearman 0.563 (SSCD_dist) and 0.552 (random swaps) on SemEval English, against 0.479 for APD and
  0.529 for DSCD, all on the same time-fine-tuned masked LM. On 16 extreme words, swapping raised
  Spearman from 0.130 to 0.627 at swap rate 0.4. It fixed the stable word "fiction" but still missed
  rare words and multi-sense words such as "chairman" and "risk". Supervised XL-LEXEME APD scored
  0.757 (Aida and Bollegala 2023).
- **Encoders.** On DWUG EN (46 targets) with APD, XL-LEXEME reached .79; CALE on XL-LEXEME .73, on
  XLM-R .71, on mBERT .66, none significantly different. CALE beat XL-LEXEME in 5 of 6 languages;
  English was the exception. Plain XLM-R reached at most .57 (Lietard and Loiseau 2026). XL-DURel
  reached ordinal alpha .67 on CoMeDi against .58 for XL-LEXEME, tied on binary WiC, and reports no
  change-detection result (Yadav and Schlechtweg 2025).
- **Transport measures.** On DWUG EN v3 with XL-LEXEME, APD and balanced optimal transport both
  scored .71 and unbalanced transport (SUS) .69 (Kishino et al. 2025). On Slovene, entropic OT
  matched APD (.707 vs .705); APD is its limiting case and it has no self-transport correction
  (Pranjic et al. 2024).
- **Ceiling.** A metric-learning method reached .774 on SemEval English against .757 for XL-LEXEME;
  no comparison was significant with 37 words (Aida and Bollegala 2024).
- **LLMs.** LLaMA 2 substitutes reached .731 on SemEval English against .547 for Card-style
  masked-LM substitutes (Periti et al. 2024). Optimised Llama 3.3 70B reached the state of the art
  on DWUG EN, while smaller models fell below XL-LEXEME (Zamora-Reina et al. 2025, abstract and
  slides only, no numbers seen). GPT-4 pair ratings fell from alpha 0.74 (development) to 0.54
  (test) (Yadav, Choppa and Schlechtweg 2024). Direct GPT-3.5 change scores reached only .251
  (Periti, Dubossarsky and Tahmasebi 2024).
- **Same genre.** In psychology abstracts, spread rose for "mental health", "mental illness" and the
  control "perception" (Baes, Haslam and Vylomova 2024). In astrophysics and NLP abstracts, a
  regularised Hotelling T2 reached Precision@50 0.60 against 0.62 for frequency growth, while
  cosine, APD and an RBF-kernel MMD reached 0.28, 0.20 and 0.12. Calibrating T2 against 1,000 period
  shuffles improved agreement with experts (Liu, Gerdes and Deltorn 2026).

### Agrees with the plan

- Replacing APD with a spread-corrected measure (Baes and Haslam 2026; Aida and Bollegala 2023; Aida
  et al. 2026).
- XL-LEXEME as the main encoder (Lietard and Loiseau 2026).
- A permutation floor; shuffle calibration improved a mean-shift score (Liu, Gerdes and Deltorn
  2026).
- Keeping LLMs to supporting roles (Periti, Dubossarsky and Tahmasebi 2024; Yadav, Choppa and
  Schlechtweg 2024).

### Conflicts with the plan or adds a risk

- J is untested anywhere. Its evidence base is indirect.
- Mean-shift scores follow frequency (PRT; Hotelling T2). J must be checked against yearly and
  per-period usage counts.
- Correlation with DWUG EN gold rewards variety of uses; transport measures and APD tie there
  (Kishino et al. 2025). Correlation alone cannot be J's acceptance criterion.
- Swap and Predict's gain over APD was shown only with a non-WiC encoder.

### Options the plan does not have yet

- Report within-period spread as its own quantity next to J.
- The Polya block test as a second binary readout, after binning XL-LEXEME scores to four levels
  (unvalidated).
- CALE (XL-LEX) and XL-DURel as pre-declared robustness encoders.
- LLaMA-style decoder substitutes for the substitution-based sense induction.
- A debiased transport measure (Sinkhorn divergence) as J's analogue; untested in this field.

## Q2. Confounds and control conditions

### Key findings

- **Discovery in the wild.** Over frequency-filtered vocabularies, the 15 most-changed known words
  ranked at best 351 (LiverpoolFC) and 3,405 (SemEval-EN) with base methods. Human checks found 20%
  (BERT PRT) to 53% real changes in LiverpoolFC top-15 lists, and 73% to 93% in SemEval-EN.
  Frequency scaling improved ranks almost everywhere, but about a third of known changes stayed at
  rank 100 or worse. With a permutation test alone, four known changes failed on LiverpoolFC
  (average rank 547 to 3,396; 5,701 with BH), while on SemEval-EN permutation tests improved ranks
  (4,412 to 617). False positives came from varied contexts without meaning change (Umarova, Lee and
  Kim 2025).
- **Confound classes.** The same study names very rare words, function words, and proper names whose
  contexts follow events (Torres). It filters vocabulary to [min/2, 2*max] of target frequency; this
  is a vocabulary filter, not per-word matching at equal n (Umarova, Lee and Kim 2025). In
  computer-science abstracts, abbreviations dominated the top changes (ux, surf) (Soni, Lerman and
  Eisenstein 2021).
- **Frequency and cosine.** In BERT, log frequency alone explained R2 = 0.13 to 0.14 of same-word
  cosine on WiC. In the top frequency decile, humans judged 54% of pairs same-sense but thresholded
  cosine only 25%. A linear frequency correction did not fix it (Zhou et al. 2022). Embedding norm
  correlates with log frequency, and norm discounting corrected it (Wannasuphoprasit et al. 2023,
  abstract only).
- **Geometry.** One to three "rogue" dimensions correlated with position and punctuation dominate
  cosine in BERT, RoBERTa, GPT-2 and XLNet; standardising dimensions removes the effect (Timkey and
  van Schijndel 2021). Sense variance depends on part of speech, sense count and sentence length,
  and first-position words look more alike (Wang and Zhang 2022, abstract only).
- **Benchmark frequency shortcuts.** In SemEval-2020, some systems correlated with frequency above
  0.8 despite frequency-controlled targets (Phan-Tat et al. 2026).
- **Topic versus meaning.** A global measure (vector movement) and a local measure (25-neighbour
  change) separated regular drift from cultural shift in static embeddings; nouns showed more local
  change. This was never validated against labels (Hamilton, Leskovec and Jurafsky 2016).
- **OCR.** Nearest-neighbour overlap with clean vectors was 5-10% higher on high-quality text;
  sentence segmentation broke even with single-character errors; the authors recommend OCR quality
  above 90%, or at least 80% (van Strien et al. 2020). Models trained from scratch on OCR text
  drifted from clean-text models as noise grew; pretrained models were not tested (Todorov and
  Colavizza 2022). Modern multilingual embedders degrade on OCR text and can be adapted (Michail et
  al. 2026, abstract only).
- **Trends.** Per-sense trend tests (Theil-Sen, Mann-Kendall) on web corpora gave 25.7% precision in
  English (Herman and Rychlý 2026, abstract only).

### Agrees with the plan

- Matched control words with a rank test, and frequency matching (Umarova, Lee and Kim 2025).
- The frequency-change distractor (Liu, Gerdes and Deltorn 2026; Phan-Tat et al. 2026).
- Subtracting within-period spread, which should cancel a word's own frequency level (Zhou et al.
  2022).
- The exploratory same-abstract topic controls; context variety without sense change was the main
  false-positive source.

### Conflicts with the plan or adds a risk

- A permutation null alone can reject real changes; keep it as a floor, not the criterion.
- No study shows whether XL-LEXEME keeps the frequency bias in cosine.
- Sentence length, target position, punctuation and OCR quality differ by decade and are not yet in
  the plan.
- No study measures OCR effects on pretrained usage vectors at inference time.
- Proper names, acronyms and method names can pass as changes.

### Options the plan does not have yet

- Regress within-period spread on log frequency across controls.
- J on norm-discounted or standardised vectors as sensitivity checks.
- Per-usage covariates: sentence length, target position, OCR score, PROPN share, all-caps share.
- An OCR noise-injection experiment on clean modern abstracts.
- Theil-Sen trends judged against control words, not a zero-slope null.

## Q3. Statistical inference, power, series, synthetic evaluation, pre-registration

### Key findings

- **Synthetic change in abstracts.** In LSC-Eval (871,337 psychology abstracts), the XL-LEXEME
  change score was insensitive to planted sentiment and intensity change and detected planted
  breadth for 2 of 6 terms; shuffled controls stayed flat. The score (XLL-LSC) is between-bin APD
  divided by the larger within-bin APD, a spread-corrected score close in spirit to J. Samples were
  50 sentences per bootstrap (Baes et al. 2025).
- **Simulation template.** Splitting SemCor so that a lemma's real senses fall unevenly between
  halves simulates change from related senses. Pseudowords merge unrelated words and make change too
  easy to detect. Simulated change correlates with polysemy and frequency; a polysemy baseline
  reached .349 against .451 for the best model (Schlechtweg and Schulte im Walde 2020).
- **Graded replacement.** Replacing targets with synonyms, antonyms, hypernyms or random words
  grades planted change; random words move embeddings most. Sense clustering under random
  replacement found only 2 to 4 clusters and cluster JSD did not track the change (Periti et al.
  2024).
- **Power in high dimensions.** Kernel and distance test power falls polynomially with dimension
  against fair alternatives, though MMD's estimation error is dimension-free. The analysis covers
  Gaussian and Laplace kernels, not the linear kernel (Ramdas et al. 2015).
- **Location versus scale.** Block MMD had power 0.25 to 0.40 for scale alternatives at n = 500, d =
  4,096, against 0.93 to 0.95 for a combined location-scale test (Song and Chen 2021).
- **Permutation validity.** Permutation-calibrated MMD controls type I error at any n and any number
  of permutations B. Power needs B >= (3/alpha^2)(ln(8/beta) + alpha(1-alpha)) (Schrab et al. 2023).
  By our arithmetic, this reaches tens of millions at alpha = 0.0005.
- **Multiple datasets.** Counting significant results overestimated effects with probability 0.963
  (100 true nulls) against 0.001 for Bonferroni partial conjunction; Fisher's version rose to 0.234
  under dependence. Recommended: Bonferroni for counting, Holm for naming (Dror et al. 2017).
- **Power in NLP.** Many NLP comparisons are underpowered; low power exaggerates findings (Card et
  al. 2020, abstract only).
- **Pre-registration.** A checklist fixes hypotheses, sample size and stopping, exclusions and
  analyses; exploratory parts are labelled and deviations reported (van Miltenburg et al. 2021).
  Objections include post-hoc hypotheses and reduced risk-taking (Søgaard et al. 2023, abstract
  only).
- **Change points.** Offline change-point methods are a cost function, a search method and a
  constraint, implemented in ruptures (Truong et al. 2020, abstract only).
- **New benchmark.** SemEval-2027 has ten periods (about 1880 to 2023), 30 English targets, sense
  JSD between consecutive periods, and training data since September 2026 (Tahmasebi et al. 2026,
  task page).

### Agrees with the plan

- Period-label permutations as the valid floor at n = 50 to 500 (Schrab et al. 2023).
- Shuffled controls stay flat (Baes et al. 2025).
- Frequency-change distractors; a pre-registered single confirmation (Schlechtweg and Schulte im
  Walde 2020; van Miltenburg et al. 2021).
- BH for screening, BY or Holm under dependence (Dror et al. 2017).

### Conflicts with the plan or adds a risk

- A spread-corrected XL-LEXEME score was already weak on planted broadening at n = 50 (Baes et al.
  2025).
- J tests location only (Song and Chen 2021, by inference).
- Tight BCa intervals do not imply power (Ramdas et al. 2015).
- "At least X of 24 significant" is a counting rule and overstates effects (Dror et al. 2017).
- Permutation counts for corrected alphas may be very large.

### Options the plan does not have yet

- A power simulation at n = 50, 100, 250 and 500 before pre-registration.
- A polysemy (spread) baseline that J must beat on the synthetic set.
- Graded planted changes, reported per grade.
- SemEval-2027 English data as a second, multi-period calibration set.
- An aggregated-kernel MMD (MMDAgg) as a fallback if J is underpowered.

## Q4. Similar studies on scientific and scholarly text

### Key findings

- **Psychology abstracts.** Spread rose for the control "perception" as well as the targets (Baes,
  Haslam and Vylomova 2024). In LSC-Eval, XL-LEXEME beat MPNet on the within-bin Breadth score for 4
  of 6 terms; the change score detected breadth for 2 of 6 (Baes et al. 2025). Note that an earlier
  summary of the same paper conflated these two scores; the corrected reading is used here.
  Documented broadenings: "addiction" (gaming, internet), "bullying" (workplace), "harassment" and
  "trauma" (Vylomova, Murphy and Haslam 2019, abstract only).
- **Computer science.** In 2.4M DBLP abstracts, abbreviations dominated change rankings.
  Top-quartile "progressive" documents got about twice the citations of the bottom quartile (Poisson
  coefficient 0.698) (Soni, Lerman and Eisenstein 2021).
- **Physics.** For "virtual" in Physical Review, journal splits and a new journal shaped the series;
  only 384 articles before 1950 had the term; affinity-propagation cluster counts tracked input size
  (Zichert and Wuthrich 2024). For "Planck", domain models kept F1 above 0.98 while general BERT
  fell to about 0.92 (Simons 2024).
- **Corpus-wide drift.** In the Royal Society Corpus, mean distance between lexical words grew while
  paradigmatic variability fell, a sign of conventionalisation (Teich et al. 2021).
- **OpenAlex coverage.** OpenAlex had abstracts for about 87% of 2015-2022 articles, against over
  92% in Web of Science and Scopus (Culbert et al. 2025). It removed closed Springer Nature
  abstracts in 2022 and, it appears, closed Elsevier abstracts in 2024; humanities publishers have
  low coverage (Kramer 2024). Between June 2023 and November 2024, empty abstracts fell from 39% to
  24% and length changed for 26% of records (Dehdarirad and Thomas 2024).
- **OpenAlex quality.** 12% of sampled abstracts had integrity issues such as truncation or
  misplaced metadata (Kim, Holst and Ginis 2026, abstract only). The topic classifier scores 0.53
  top-1 on average, 0.72 with complete metadata; field accuracy is unmeasured (Li et al. 2024).
- **Science of science.** New ideas became core concepts when used consistently and spread across
  unrelated authors (Cheng et al. 2023, abstract only).

### Agrees with the plan

- Dropping APD and using equal-n matched controls (Baes, Haslam and Vylomova 2024).
- Permutation tests with BH on scientific series (Zichert and Wuthrich 2024).
- Pooled windows for sparse, OCR-heavy early decades.

### Conflicts with the plan or adds a risk

- Abstract missingness is not random and changes by snapshot; no study measures it by decade or
  field.
- One abstract in eight may not be abstract text.
- Field labels are noisy, possibly more so for old records.
- Venue composition within a field can create spurious change.
- Acronym and name collisions in CS and AI targets, with cased input.

### Options the plan does not have yet

- Audit availability, integrity and field purity per field-decade cell.
- Freeze the snapshot and store each usage's text or hash, publisher and source.
- Psychology held-out candidates: "addiction", "bullying".
- Exploratory link between change and citations.

## Q5. Sense-level methods

### Key findings

- **Clustering.** On DWUG DE Sense (24 words), spectral clustering reached ARI 0.771, WSBM 0.710,
  correlation clustering and Chinese Whispers 0.622. All but Chinese Whispers scored lower on
  19th-century uses; agreement was alpha 0.83 on old uses against 0.90 on new. Tuning on
  sense-induction ARI beat tuning on change scores, which overfit with few words (Schlechtweg et al.
  2025).
- **Edge density.** With six annotation rounds, German clusters reached median ARI 0.81 against
  sense labels. Re-clustering the same graph gave ARI 0.84 to 0.98. The authors favour many
  annotated edges over many uses (Schlechtweg et al. 2024). Adding XL-LEXEME-based predicted edges
  raised ARI for all algorithms; SBM-binomial was slightly better than correlation clustering
  (Noble, Periti and Tahmasebi 2024).
- **Quantification.** In LeQua 2024 (28 classes), relative absolute error was 2.31 for plain
  counting, 1.35 for ACC, 1.19 for PACC, 1.16 for SLD/EM; on absolute error the gap almost vanished
  (Esuli et al. 2024). Over 40 datasets, adjusted counting beat plain counting in binary tasks (AE
  0.324 vs 0.529) but not in multiclass (0.708 vs 0.696), where HDx, EM, GPAC and energy-distance
  methods did best (Schumacher et al. 2025).
- **Intervals.** Bootstrapping both the labelled set and the test set gave the best quantifier
  intervals, but 95% regions covered only 0.56 to 0.87 (Moreo and Salvati 2025). A Bayesian binary
  quantifier gave 50% intervals of about 0.13 width at n = 100 with a weak classifier; EMQ
  undercovered (Igiraneza et al. 2025).
- **LLM labellers.** GPT-4o scored F1 82.3 on dictionary-sense selection (supervised 83.0) and 82.5
  against 91.25 for an expert; prompt choice moved scores about 5 points; shuffling options hurt
  small models (Meconi et al. 2025). Zero-shot open models scored 0.559 (8B) to 0.753 (405B) (Basile
  et al. 2025).
- **Definitions.** Generated cluster definitions matched the right English cluster 69.17% of the
  time (Kutuzov et al. 2024).
- **New-sense detection.** In AXOLOTL-24, the top system on ARI and F1 predicted no novel senses
  (Fedorova et al. 2024).
- **Design.** A position paper argues against separate per-period clusterings and favours
  incremental clustering (Tahmasebi and Periti 2024). Graph clustering with cross-period matching
  was tuned on synthetic data only (Ma, Strube and Zhao 2024).

### Agrees with the plan

- Pair scores plus clustering as an aid to hand-written sense lists; definition generation as a
  drafting aid.
- Correcting sense counts by quantification.
- A frontier LLM as labeller, if its confusion matrix is estimated on hand labels.

### Conflicts with the plan or adds a risk

- Correlation clustering was not the best clusterer (Schlechtweg et al. 2025).
- Adjusted classify and count does not help with three or more senses (Schumacher et al. 2025).
- Quantifier intervals undercover; shares from n = 50 are too wide for moderate shifts (Igiraneza et
  al. 2025, rough sizing: a 95% interval of about plus or minus 0.25 at n = 100).
- Older decades give lower sense quality and human agreement.

### Options the plan does not have yet

- Compare correlation clustering with spectral clustering and weighted SBMs.
- Tune on ARI against hand labels.
- SLD/EM, PACC or energy-distance quantifiers; collapse to new-sense versus rest where possible.
- New-sense precision and recall as an explicit metric.
- One clustering over all decades per word, or classification against a fixed list.

## Q6. Domain shift and critiques of the field

### Key findings

- **Small samples.** Downsampling SemEval corpora cut performance by 67% on average, with high
  variance (Ehrenworth and Keith 2023, abstract only).
- **Planted form swaps.** Replacing "guns" with "taxes" gave an APD of 0.251 between original and
  planted "taxes", close to 0.242 within original "taxes" and far from 0.715 between the two words.
  Domain fine-tuning did not help (Hoeken et al. 2023).
- **Benchmark critique.** SemEval-2020 English has POS and lemma errors, OCR errors and cut-off
  sentences (22 in the first 100 rows of ENG1), agreement about 0.52, and one word moves accuracy by
  about 2.7 points (Phan-Tat et al. 2026). The original SemEval graphs were not optimal for
  evaluation (Schlechtweg et al. 2024).
- **Historical models.** Pre-training from scratch beat adapting BERT for historical English, but
  differences faded after the 18th century; the authors cite prior work that subword tokenisation
  breaks on misspellings (Manjavacas and Fonteyn 2022). HistBERT gave small gains (10 to 12 of 16
  words significant) (Qiu and Xu 2022).
- **Domain transfer.** The model-human gap on target-sense verification was 3.8 points in computer
  science but 8.6 in medicine (Breit et al. 2021). Temporal word-in-context agreement was only alpha
  0.439 (Loureiro et al. 2022).
- **Yearly significance.** With up to 100,000 permutations and BH, almost every yearly interval was
  significant (Zichert and Wuthrich 2024).

### Agrees with the plan

- A single unadapted XL-LEXEME for all periods; the corpus starts in the 1950s.
- Matched-control rank test over a bare permutation floor.

### Conflicts with the plan or adds a risk

- n = 50 held-out comparisons will be much noisier than development comparisons.
- A synthetic set built by form swaps may not move contextual vectors; check that J responds before
  tuning on it.
- OCR, not older English, is the main shift in old decades.

### Options the plan does not have yet

- Calibration runs at n = 50 and 100.
- WiC-TSV computer-science items as a check of XL-LEXEME on technical senses.
- Double annotation with agreement reported for any pair validation.

## Recommendations for the inference plan

### Adopt

1. **Keep J as the main measure, with the controls rank test as the criterion and permutations as
   the floor.** Evidence: APD tracks spread (Baes and Haslam 2026); within-versus-cross logic works
   (Aida et al. 2026; Aida and Bollegala 2023); permutation alone can lose true changes (Umarova,
   Lee and Kim 2025). The evidence for J is indirect.
2. **Report within-period spread, APD and J side by side** on every calibration set, and state that
   J tests location only (Baes and Haslam 2026; Song and Chen 2021).
3. **Calibrate on DWUG EN V2 or V3** with paired bootstrap intervals over targets, a
   leave-one-word-out check, and a log-frequency-ratio baseline that J must beat (Schlechtweg et al.
   2024; Phan-Tat et al. 2026).
4. **Keep XL-LEXEME; pre-declare CALE (XL-LEX) and XL-DURel as robustness encoders** (Lietard and
   Loiseau 2026; Yadav and Schlechtweg 2025).
5. **State the held-out pass rule as a partial-conjunction test** (Bonferroni or Holm), with BY or
   Holm for confirmatory claims and BH for screening (Dror et al. 2017).
6. **Pre-register** n per comparison, matching rules, exclusions (OCR, integrity, minimum usages),
   correction, pass rule, change-point penalty, and how a failure will be reported (van Miltenburg
   et al. 2021; Søgaard et al. 2023; Truong et al. 2020).
7. **Freeze the OpenAlex snapshot** and store each usage's text or hash, publisher and abstract
   source (Kramer 2024; Dehdarirad and Thomas 2024).

### Change or drop

8. **Redesign the synthetic set.** Plant change by reweighting real related senses and by graded
   relatedness (near-sense, hypernym-like broadening, unrelated); add a spread-only broadening case
   and an OCR-noise distractor; report detection per grade, injection level and n (Schlechtweg and
   Schulte im Walde 2020; Periti et al. 2024; Baes et al. 2025; Hoeken et al. 2023).
9. **Add confound covariates and filters**: sentence length, target position, OCR score, PROPN and
   all-caps share, abstract integrity; check that J does not track their between-period gap (Wang
   and Zhang 2022; van Strien et al. 2020; Soni, Lerman and Eisenstein 2021; Kim, Holst and Ginis
   2026).
10. **Do not expect part-of-speech matching to help**; keep it cheap, but frequency and spread
    matching matter more (Umarova, Lee and Kim 2025).
11. **Judge yearly trends against control words**, not a zero-slope null; prefer effect sizes over
    p-values (Herman and Rychlý 2026; Zichert and Wuthrich 2024).
12. **Sense stage**: compare correlation clustering with spectral clustering and SBMs; tune on ARI
    against hand labels; replace plain ACC with SLD/EM, PACC or energy-distance quantifiers,
    collapsing to binary where possible; treat quantifier intervals as approximate; add new-sense
    recall; avoid share comparisons at n = 50 (Schlechtweg et al. 2025; Schumacher et al. 2025;
    Moreo and Salvati 2025; Igiraneza et al. 2025; Fedorova et al. 2024).

### Test first

13. **Power simulation** of the full test (J, controls, correction) at n = 50, 100, 250 and 500 on
    planted changes, before fixing the pass rule (Ramdas et al. 2015; Card et al. 2020; Ehrenworth
    and Keith 2023).
14. **Frequency check**: regress spread and J on log frequency across controls; correlate J with
    per-target frequency change (Zhou et al. 2022; Liu, Gerdes and Deltorn 2026).
15. **OCR injection** on clean modern usages, measuring how J and spread move (Todorov and Colavizza
    2022; Michail et al. 2026).
16. **Standardised-vector rerun** of J to rule out rogue dimensions (Timkey and van Schijndel 2021).
17. **Corpus audit** of availability, integrity and field purity per field-decade cell (Culbert et
    al. 2025; Li et al. 2024).

### Open risks, where evidence is thin

- J has no published validation; the closest spread-corrected XL-LEXEME score was weak on planted
  broadening (Baes et al. 2025).
- No source covers XL-LEXEME under OCR, BCa or cluster bootstraps for embedding distances, or
  linear-kernel MMD on sentence embeddings at n = 50 to 500.
- No validated method separates topic change from sense change.
- No study tests whether synthetic results transfer to real change.
- With about 46 held-out comparisons, intervals will be wide.
- Spread may drift corpus-wide by decade (Baes, Haslam and Vylomova 2024; Teich et al. 2021).

## Claims not verified

No finding was refuted, and none was left unverified. Several were read by abstract only:
Wannasuphoprasit et al. 2023; Wang and Zhang 2022; Michail et al. 2026; Herman and Rychlý 2026; Card
et al. 2020; Søgaard et al. 2023; Truong et al. 2020; Kim, Holst and Ginis 2026; Vylomova, Murphy
and Haslam 2019; Cheng et al. 2023; Ehrenworth and Keith 2023; Zamora-Reina et al. 2025 (abstract
and slide text, no numbers).

Disagreements between findings, resolved here: Liu, Gerdes and Deltorn 2026 was summarised from the
abstract in four places as "embedding metrics reached P@50 0.60 and correlated about 0.6 with
frequency"; the full read shows both numbers belong to the Hotelling T2 alone, and one abstract
entry wrongly listed six extra authors. Phan-Tat et al. 2026 was set aside in Q3 as giving no
numbers, but full reads in Q2 and Q6 gave them. Baes, Haslam and Vylomova 2024 is listed as an arXiv
preprint in Q1 and as ACL 2024 in Q4; the ACL venue is used.

Searched for but not found or not verified:

- A measure equal to J, energy distance or MMD benchmarked on DWUG EN, SemEval-2020 English or the
  LSCD benchmark. MMD-Sense-Analysis (Mitsuzawa 2025) reports no benchmark numbers.
- Periti and Montanelli 2024 (ACM Computing Surveys): exists, but pages returned HTTP 403.
- An Aida and Bollegala paper on unbalanced transport: none; the transport paper is Kishino et al.
  2025.
- 2025 LChange papers on measures: none found. Goworek and Dubossarsky 2026 does not discuss
  normalising APD by within-period distance.
- AXOLOTL-24 graded results in English: none (no English data).
- Zhou, Tahmasebi and Dubossarsky 2023; Tang et al. 2023: metadata or numbers seen but not used.
- Zamora-Reina et al. 2025: exact numbers only in slide images.
- How APD-type measures behave as n varies, beyond Liu, Medlar and Glowacka 2021: none found.
- Decoder-LLM hidden states beating XL-LEXEME on English graded change: none found.
- Kaiser et al. 2021; Hill and Hengchen 2019; Wendlandt et al. 2018; Giulianelli et al. 2020; Noble
  et al. 2021: metadata or abstracts only, not cited.
- OCR effects on pretrained contextual or XL-LEXEME embeddings at inference time: none found.
- Validation of same-abstract control words as a topic control: none found.
- A validated contextual method separating topic from meaning change: none. CUSP (Ezoe and Hisano
  2026) reports no numbers.
- Whether XL-LEXEME keeps BERT's frequency bias in cosine: no evidence.
- Validity of shuffled-period controls for contextual models: only a caveat in Schlechtweg et al.
  2019.
- Change-point or trend detection on yearly contextual change scores, and usages needed per step:
  none found.
- Basile and McGillivray 2018 using change points: not supported.
- Dror et al. 2018; Benjamini and Yekutieli 2001; Kanjirangat et al. 2020; Rosin and Radinsky 2022:
  snippets only.
- BCa or document-level bootstrap for embedding distances: none found.
- Transfer from synthetic to real change: untested (LSC-Eval says so).
- Linear-kernel MMD or energy distance on sentence-transformer embeddings at n = 50 to 500: none
  found.
- McMahan and Evans 2018; Hall, Jurafsky and Manning 2008; Betti and colleagues; Wevers and Koolen
  2020; Bizzoni et al. 2019; Aguilar-Valdez and Degaetano-Ortlieb 2026; Sommerauer and Fokkens 2019;
  Paharia, Pozi and Jatowt 2021; Zhou et al. 2018; Alperin et al. 2024; Baes et al. 2023: not read,
  abstract only, or omitted.
- Contextual-embedding studies of AI terms (attention, alignment, embedding) other than Liu, Gerdes
  and Deltorn 2026: none found.
- OpenAlex abstract coverage by decade or field, and field-level label accuracy: none found.
- How Cheng et al. 2023 measured consistent usage: not confirmed.
- Kibria et al. 2024; Sumanathilaka et al. 2024/2025; Hagen 2025; Esuli et al. 2023 (book); KDEy
  (Moreo et al.): not verified.
- A 2025-2026 paper on sense shares with quantification correction, or quantification applied to
  diachronic sense shares: none found.
- Quantifier behaviour as the number of classes grows: not analysed directly.
- Human-human agreement baselines for LLM use-pair annotation: none found.
- An evaluation of XL-LEXEME on historical English or OCR text: none found.
- English WiC or graded change datasets for CS, AI or social-science vocabulary: none with agreement
  figures. BioWiC results could not be read.
- Fine-tuning versus off-the-shelf models for change in scientific text: no head-to-head study.
- Published failed replications of specific change findings; leave-one-target-out analyses on DWUG
  EN: none found.
- A post-2020 Dubossarsky-led critique as such; Hengchen et al. challenges list; Periti and
  Tahmasebi 2024 (LChange): not read.

## Sources

- Baes, N., Haslam, N. (2026). Threshold-Calibrated Word Sense Disambiguation: Semantic Broadening
  Without Sense Redistribution in Schizophrenia. LChange'26, pp. 50-74.
  https://aclanthology.org/2026.lchange-1.5.pdf (full)
- Aida, T., Mochihashi, D., Takamura, H., Ogiso, T., Komachi, M. (2026). Statistical Semantic Change
  Detection via Usage Similarities. LChange'26, pp. 20-26.
  https://aclanthology.org/2026.lchange-1.2.pdf (full)
- Aida, T., Bollegala, D. (2023). Swap and Predict. Findings of EMNLP 2023, pp. 7753-7772.
  https://arxiv.org/pdf/2310.10397 (full)
- Aida, T., Bollegala, D. (2024). A Semantic Distance Metric Learning approach for Lexical Semantic
  Change Detection. Findings of ACL 2024, pp. 7570-7584. https://arxiv.org/html/2403.00226v3 (full)
- Lietard, B., Loiseau, G. (2026). CALE: Concept-Aligned Embeddings. EACL 2026.
  https://arxiv.org/html/2508.04494v2 (full)
- Kishino, R., Yamagiwa, H., Nagata, R., Yokoi, S., Shimodaira, H. (2025). Quantifying Lexical
  Semantic Shift via Unbalanced Optimal Transport. ACL 2025, pp. 15913-15933.
  https://arxiv.org/html/2412.12569v2 (full)
- Yadav, S., Schlechtweg, D. (2025). XL-DURel. Findings of IJCNLP-AACL 2025, pp. 338-351.
  https://arxiv.org/html/2507.14578v2 (full)
- Periti, F., Cassotti, P., Dubossarsky, H., Tahmasebi, N. (2024). Analyzing Semantic Change through
  Lexical Replacements. ACL 2024, pp. 4495-4510. https://arxiv.org/html/2404.18570v1 (full)
- Zamora-Reina, F. D., Bravo-Marquez, F., Schlechtweg, D., Arefyev, N. (2025). Can Large Language
  Models Compete with Specialized Models in Lexical Semantic Change Detection? ECAI 2025, pp.
  4201-4208. https://garrafao.github.io/publications/251103-zamora-llm-lscd-slides.pdf (abstract and
  slides)
- Yadav, S., Choppa, T., Schlechtweg, D. (2024). Towards Automating Text Annotation. arXiv
  2407.04130. https://arxiv.org/html/2407.04130v1 (full)
- Periti, F., Dubossarsky, H., Tahmasebi, N. (2024). (Chat)GPT v BERT. Findings of EACL 2024, pp.
  420-436. https://arxiv.org/html/2401.14040v3 (full)
- Baes, N., Haslam, N., Vylomova, E. (2024). A Multidimensional Framework for Evaluating Lexical
  Semantic Change with Social Science Applications. ACL 2024, pp. 1390-1415.
  https://arxiv.org/html/2406.06052v1 (full)
- Liu, J., Gerdes, K., Deltorn, J.-M. (2026). Beyond frequency measures. JADT 2026, pp. 232-241.
  https://arxiv.org/pdf/2609.18804 (full)
- Pranjic, M., Dobrovoljc, K., Pollak, S., Martinc, M. (2024). Tracking Semantic Change in Slovene.
  arXiv 2402.16596. https://arxiv.org/html/2402.16596v2 (full)
- Umarova, K., Lee, L., Kim, L. (2025). Current Semantic-change Quantification Methods Struggle with
  Discovery in the Wild. EMNLP 2025.
  https://www.cs.cornell.edu/home/llee/papers/semantic-shift-discovery-emnlp25.pdf (full)
- Zhou, K., Ethayarajh, K., Card, D., Jurafsky, D. (2022). Problems with Cosine as a Measure of
  Embedding Similarity for High Frequency Words. ACL 2022.
  https://aclanthology.org/2022.acl-short.45.pdf (full)
- Wannasuphoprasit, S., Zhou, Y., Bollegala, D. (2023). Solving Cosine Similarity Underestimation
  between High Frequency Words by l2 Norm Discounting. Findings of ACL 2023.
  https://aclanthology.org/2023.findings-acl.550 (abstract)
- Timkey, W., van Schijndel, M. (2021). All Bark and No Bite. EMNLP 2021.
  https://aclanthology.org/2021.emnlp-main.372.pdf (full)
- Wang, Y., Zhang, Y. (2022). Lost in Context? arXiv 2208.09669. https://arxiv.org/abs/2208.09669
  (abstract)
- Phan-Tat, B., Heylen, K., Geeraerts, D., De Pascale, S., Speelman, D. (2026). Evaluating the
  Evaluator. arXiv 2604.13232. https://arxiv.org/html/2604.13232v1 (full)
- Hamilton, W. L., Leskovec, J., Jurafsky, D. (2016). Cultural Shift or Linguistic Drift? EMNLP
  2016. https://pmc.ncbi.nlm.nih.gov/articles/PMC5452980 (full)
- van Strien, D., Beelen, K., Coll Ardanuy, M., Hosseini, K., McGillivray, B., Colavizza, G. (2020).
  Assessing the Impact of OCR Quality on Downstream NLP Tasks. ICAART 2020.
  https://www.scitepress.org/Papers/2020/91690/pdf/index.html (full)
- Todorov, K., Colavizza, G. (2022). An Assessment of the Impact of OCR Noise on Language Models.
  ICAART 2022. https://arxiv.org/pdf/2202.00470 (full)
- Michail, A., Psychias, S., Opitz, J., Clematide, S. (2026). A Recipe for Adapting Multilingual
  Embedders to OCR-Error Robustness and Historical Texts. LREC 2026.
  https://aclanthology.org/2026.lrec-1.71/ (abstract)
- Herman, O., Rychlý, P. (2026). Detecting Subtle Sense Shift with Polysemy-Aware Trends. EACL 2026.
  https://aclanthology.org/2026.eacl-short.2/ (abstract)
- Baes, N., Merx, R., Haslam, N., Vylomova, E., Dubossarsky, H. (2025). LSC-Eval. Findings of ACL
  2025, pp. 10905-10939. https://arxiv.org/html/2503.08042v2 (full)
- Schlechtweg, D., Schulte im Walde, S. (2020). Simulating Lexical Semantic Change from
  Sense-Annotated Data. EvoLang 13. https://arxiv.org/pdf/2001.03216 (full)
- Ramdas, A., Reddi, S. J., Poczos, B., Singh, A., Wasserman, L. (2015). On the Decreasing Power of
  Kernel and Distance Based Nonparametric Hypothesis Tests in High Dimensions. AAAI 2015.
  https://ar5iv.arxiv.org/html/1406.2083 (full)
- Song, H., Chen, H. (2021). A fast and effective kernel two-sample test for large-scale data. arXiv
  2110.03118. https://arxiv.org/html/2110.03118v2 (full)
- Schrab, A., Kim, I., Albert, M., Laurent, B., Guedj, B., Gretton, A. (2023). MMD Aggregated
  Two-Sample Test. JMLR 24(194). https://ar5iv.labs.arxiv.org/html/2110.15073 (full)
- Dror, R., Baumer, G., Bogomolov, M., Reichart, R. (2017). Replicability Analysis for Natural
  Language Processing. TACL 5. https://ar5iv.labs.arxiv.org/html/1709.09500 (full)
- Card, D., Henderson, P., Khandelwal, U., Jia, R., Mahowald, K., Jurafsky, D. (2020). With Little
  Power Comes Great Responsibility. EMNLP 2020. https://arxiv.org/abs/2010.06595 (abstract)
- van Miltenburg, E., van der Lee, C., Krahmer, E. (2021). Preregistering NLP Research. NAACL 2021.
  https://ar5iv.labs.arxiv.org/html/2103.06944 (full)
- Søgaard, A., Hershcovich, D., de Lhoneux, M. (2023). A Two-Sided Discussion of Preregistration of
  NLP Research. EACL 2023. https://aclanthology.org/2023.eacl-main.6 (abstract)
- Truong, C., Oudre, L., Vayatis, N. (2020). Selective review of offline change point detection
  methods. Signal Processing 167. https://arxiv.org/abs/1801.00718 (abstract)
- Tahmasebi, N., Cassotti, P., Morger, F., Siciliani, L., Calo, E., Mosteiro, P., De Pascale, S.,
  Fedorova, M. (2026). SemEval-2027: Task on Semantic Change Across Multiple Time Periods. Task
  page. https://www.changeiskey.org/event/2027-semeval/ (full)
- Soni, S., Lerman, K., Eisenstein, J. (2021). Follow the Leader. JASIST 72(4).
  https://arxiv.org/pdf/1909.04189v2 (full)
- Zichert, M., Wuthrich, A. (2024). Tracing the Development of the Virtual Particle Concept Using
  Semantic Change Detection. CHR 2024. https://arxiv.org/html/2410.16855v1 (full)
- Culbert, J. H., Hobert, A., Jahn, N., Haupka, N., Schmidt, M., Donner, P., Mayr, P. (2025).
  Reference coverage analysis of OpenAlex compared to Web of Science and Scopus. Scientometrics
  130(4). https://arxiv.org/html/2401.16359v3 (full)
- Kramer, B. (2024). More open abstracts? Comparing abstract coverage in Crossref and OpenAlex.
  Sesame Open Science blog.
  https://bmkramer.github.io/SesameOpenScience_site/thought/202411_open_abstracts (full)
- Kim, S., Holst, V., Ginis, V. (2026). One in Eight OpenAlex Abstracts Has Integrity Issues. arXiv
  2605.20168. https://arxiv.org/abs/2605.20168 (abstract)
- Dehdarirad, H., Thomas, J. (2024). Investigating the trends in the abstract and reference sections
  of OpenAlex records. Poster, UCL EPPI Centre.
  https://discovery.ucl.ac.uk/10207002/1/Investigating%20the%20trends%20in%20the%20abstract%20and%20reference%20sections%20of%20OpenAlex%20records.pdf
  (full)
- Li, L., Dinh, L., Hu, S., Hemphill, L. (2024). Academic collaboration on large language model
  studies increases overall but varies across disciplines. arXiv 2408.04163.
  https://arxiv.org/html/2408.04163 (full)
- Teich, E., Fankhauser, P., Degaetano-Ortlieb, S., Bizzoni, Y. (2021). Less is More/More Diverse.
  Frontiers in Communication 5. https://www.frontiersin.org/article/10.3389/fcomm.2020.620275 (full)
- Simons, A. (2024). Meaning at the Planck scale? arXiv 2411.14073.
  https://arxiv.org/html/2411.14073v1 (full)
- Vylomova, E., Murphy, S., Haslam, N. (2019). Evaluation of Semantic Change of Harm-Related
  Concepts in Psychology. LChange 2019. https://aclanthology.org/W19-4704/ (abstract)
- Cheng, M., Smith, D. S., Ren, X., Cao, H., Smith, S., McFarland, D. A. (2023). How New Ideas
  Diffuse in Science. American Sociological Review 88(3).
  https://econpapers.repec.org/RePEc:sae:amsocr:v:88:y:2023:i:3:p:522-561 (abstract)
- Schlechtweg, D., Zamora-Reina, F. D., Bravo-Marquez, F., Arefyev, N. (2025). Sense through time.
  Language Resources and Evaluation 59.
  https://thestacks.libaac.de/server/api/core/bitstreams/2334f1df-2e13-4142-8925-4a141263c1ec/content
  (full)
- Schlechtweg, D., Cassotti, P., Noble, B., Alfter, D., Schulte im Walde, S., Tahmasebi, N. (2024).
  More DWUGs. EMNLP 2024. https://aclanthology.org/2024.emnlp-main.796.pdf (full)
- Noble, B., Periti, F., Tahmasebi, N. (2024). Improving Word Usage Graphs with Edge Induction.
  LChange 2024. https://aclanthology.org/2024.lchange-1.9.pdf (full)
- Esuli, A., Moreo, A., Sebastiani, F., Sperduti, G. (2024). An Overview of LeQua 2024. LeQua 2024
  proceedings. https://lq-2024.github.io/proceedings/Esuli2024.pdf (full)
- Schumacher, T., Strohmaier, M., Lemmerich, F. (2025). A Comparative Evaluation of Quantification
  Methods. JMLR 26(55). https://arxiv.org/html/2103.03223v5 (full)
- Moreo, A., Salvati, N. (2025). An Efficient Method for Deriving Confidence Intervals in
  Aggregative Quantification. LeQua 2025 proceedings.
  https://lq-2025.github.io/proceedings/02Moreo.pdf (full)
- Igiraneza, A. B., Fraser, C., Hinch, R. (2025). Estimating prevalence with precision and accuracy.
  arXiv 2507.06061. https://arxiv.org/html/2507.06061v1 (full)
- Meconi, D., Stirpe, S., Martelli, F., Lavalle, L., Navigli, R. (2025). Do Large Language Models
  Understand Word Senses? arXiv 2509.13905. https://arxiv.org/html/2509.13905v1 (full)
- Basile, P., Siciliani, L., Musacchio, E., Semeraro, G. (2025). Exploring the Word Sense
  Disambiguation Capabilities of Large Language Models. arXiv 2503.08662.
  https://arxiv.org/html/2503.08662v1 (full)
- Kutuzov, A., Fedorova, M., Schlechtweg, D., Arefyev, N. (2024). Enriching Word Usage Graphs with
  Cluster Definitions. LREC-COLING 2024, pp. 6189-6198. https://arxiv.org/html/2403.18024v1 (full)
- Fedorova, M., Mickus, T., Partanen, N., Siewert, J., Spaziani, E., Kutuzov, A. (2024). AXOLOTL'24
  Shared Task. LChange 2024, pp. 72-91. https://arxiv.org/html/2407.04079v1 (full)
- Ma, X., Strube, M., Zhao, W. (2024). Graph-based Clustering for Detecting Semantic Change Across
  Time and Languages. EACL 2024. https://arxiv.org/html/2402.01025v1 (full)
- Tahmasebi, N., Periti, F. (2024). Towards more complete solutions for Lexical Semantic Change.
  LChange 2024, pp. 108-119. https://aclanthology.org/2024.lchange-1.10.pdf (full)
- Ehrenworth, J., Keith, K. (2023). Literary Intertextual Semantic Change Detection. LChange 2023,
  pp. 1-14. https://aclanthology.org/2023.lchange-1.1/ (abstract)
- Hoeken, S., Alacam, O., Fokkens, A., Sommerauer, P. (2023). Methodological Insights in Detecting
  Subtle Semantic Shifts. Findings of EMNLP 2023, pp. 3662-3675.
  https://aclanthology.org/2023.findings-emnlp.237.pdf (full)
- Manjavacas, E., Fonteyn, L. (2022). Adapting vs. Pre-training Language Models for Historical
  Languages. JDMDH. https://jdmdh.episciences.org/9690/pdf (full)
- Breit, A., Revenko, A., Rezaee, K., Pilehvar, M. T., Camacho-Collados, J. (2021). WiC-TSV. EACL
  2021. https://ar5iv.labs.arxiv.org/html/2004.15016 (full)
- Loureiro, D., et al. (2022). TempoWiC. COLING 2022. https://ar5iv.labs.arxiv.org/html/2209.07216
  (full)
- Qiu, W., Xu, Y. (2022). HistBERT. arXiv 2202.03612. https://ar5iv.labs.arxiv.org/html/2202.03612
  (full)
