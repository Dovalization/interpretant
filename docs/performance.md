# Pipeline performance

*Where the pipelines' time and memory go, what was changed to cut them, and what each change
did. Started 2026-11-16 from the speed records then spread over the decision agenda and
`docs/methods.md`. Figures come from the remote runner (Linux x86_64, 12 CPUs, which are 6
physical cores with two threads each; an NVIDIA RTX 4070 SUPER; 31 GB of memory; ten worker
processes) unless they say otherwise.*

## How speed work is done

- **Profile before changing anything.** py-spy records the whole pipeline (`uvx py-spy@0.4.3
  record --subprocesses --nonblocking --rate 20 --format speedscope`, started as the parent of
  `dvc repro`, since the machine lets it trace only processes it starts; it follows the workers
  through DVC's shell), and a CPU snapshot of every process is taken every 30 seconds. py-spy is
  not a project dependency. It costs 12–18% of one core: the profiled pass of run 7c ran at 538
  texts a second, as unprofiled run 7b had. The profile names the process that limits each stage
  and the functions it spends its time in. Twice the bottleneck guessed beforehand was wrong:
  srsly's registry lookups, then spaCy tokenizing in the main process; a third guess (moving the
  row-building into the workers, "30–40% faster") was measured as no change.
- **Check every change against the outputs.** A full run follows each round, and every stage's
  output hash is compared with the previous run's (`dvc.lock`). A change meant to keep the
  outputs must give the same hashes; a change that alters them (a new hash for near-duplicates)
  has its differences listed and reviewed.
- **Use the library's intended path.** spaCy's, Polars' and datasketch's documentation are
  checked for the supported way to do a step before any code of the project's own.
- **Measure the gain after the change too.** The store's batching (below) was measured only
  after it was built, and gained 5%.
- **Do not rerun what cannot change.** A code change that cannot affect a stage's outputs (most
  often in the catalog package, which every stage lists) is recorded with `dvc commit -f
  <stage>` instead of a full rerun.

## How each corpus stage uses processes

Every worker pool starts its processes with `spawn`: Polars runs its own threads, and its
documentation warns that `fork` can then deadlock a worker.

- **Word repairs:** repairing, splitting glued words and joining split words run by part in
  worker processes; the corpus-wide counts between them are lazy Polars queries in the main
  process.
- **spaCy pass:** each worker takes whole parts, largest first (a part holds at most 10,000
  texts, 1.4% of the corpus), annotates them in batches of 256 texts and writes their cache
  files; no document crosses processes. The pipeline ends with spaCy's `doc_cleaner`, which drops
  the tok2vec tensor: it is never cached or read, and it made each document about three times as
  large to hold (2026-11-13).
- **Sentence languages:** each worker takes whole parts with its own copy of lingua's models
  (about 690 MB) and runs lingua on one core (`RAYON_NUM_THREADS=1`).
- **Cleaning:** each worker takes whole parts.
- **Corpus build:** the corpus-level rules read the whole table in the main process; the
  near-duplicate signatures are made by part in worker processes, each abstract's shingles built
  as it is visited and only its signature kept (about 1 kB; the corpus's shingles held at once
  would take about 15 GB, a calculation); only the comparison runs in order.

## Full runs

From run 7c, seconds per stage. Run 7c's total is the whole `dvc repro`; the later totals add
up the stages.

| Run | Date | Total | Word repairs | spaCy pass | Sentence languages | Cleaning | Corpus build | Report |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Run 7c | 2026-11-15 | 42.4 min | 155 | 1,482 | 347 | 272 | 219 | – |
| First round's check | 2026-11-16 | 28.9 min | 145 | 942 | 246 | 214 | 157 | 27 |
| Staging-table check (build and report only) | 2026-11-16 | – | – | – | – | – | 128 | 1 |
| Second round's check | 2026-11-16 | 19.3 min | 115 | 657 | 122 | 211 | 51 | 1 |
| Exact near-duplicate check (build and report only) | 2026-11-16 | – | – | – | – | – | 62 | 1 |
| Run 8 (lower-case glued words) | 2026-11-16 | 21.1 min | 220 | 654 | 121 | 210 | 62 | 1 |

Earlier runs, as recorded at the time:

- **Run 1**, the first full build (705,283 abstracts): the spaCy pass about 240–350 abstracts a
  second, about 47 minutes across restarts, with a peak of about 16 GB; `build-corpus` about 4.5
  minutes, of which near-duplicates 2 min 54 s. On the Mac, run 1's workers spent 44% in named
  entity recognition, 21% in tok2vec, 12% in the attribute ruler, 8% in lingua, 6% in the
  lemmatizer and 3.5% in the span ruler.
- **Run 2:** the spaCy pass about 500 abstracts a second. It held every part's rows until the
  end and reached 25 of the machine's 31 GB.
- **Run 3:** the spaCy pass 19 min 40 s (about 654 a second), sentence languages 5 min 30 s,
  cleaning 3 min 30 s and 40 s, the corpus build about 3.6 minutes. The machine's peak was about
  15 GB (the main process 5.2 GB). A pattern change reran about 9 minutes of stages, a language
  setting about 14.
- **Run 4:** the spaCy pass 22 min 50 s, sentence languages 5 min 34 s, cleaning 4 min 05 s,
  the corpus build 3 min 36 s.
- **Run 7b:** about 40 minutes: the spaCy pass 23.6, sentence languages 5.9, cleaning 4.5, the
  corpus build 3.6 (near-duplicates 2.9), the glued-word count 2.0, and the same 31-second
  metadata check in four stages. It changed 199 of 705,283 texts.
- **Run 7c:** joining the split words took 43 s on one process over all texts (in worker
  processes since the first round).

## Memory

Peaks from the run log (`getrusage` in each command's main process): the corpus build about
13 GB, the word repairs 11–12 GB, the report 4.6–6.4 GB, cleaning 3.3–4.2 GB, sentence
languages about 2.6 GB, the spaCy pass's main process 5.6 GB in run 7c and 3.6 GB after the
first round. In the second round the pass's and the language stage's main processes peaked at
about 0.7 GB, each spaCy worker held about 2 GB, and the word repairs' main process 9.1 GB.
The log's figure for the largest worker has equalled the main process's in every record, so it
is not yet a worker's peak (an open item, below).

- **`gc.freeze` before spaCy forked its workers** (2026-11-13, `6d4c9d41`): one part on ten
  workers used 17 GB, about 1 GB of it private to each worker, as the workers' garbage
  collection copied the pages of the objects they inherited; freezing saved about 1.5 GB per
  run. Gone since the second round, whose workers are spawned and read their own parts.
- **The old lemma-vote pass** queued all of its input through `ProcessPoolExecutor.map` (19 GB);
  a bounded queue of two chunks per worker kept its memory flat.

## Changes

### Before the rebuild's speed rounds (2026-11-12 and 13)

- **The small spaCy model for the pass** (2026-11-12): one CPU process ran 19,270 words a
  second, `en_core_web_trf` on the GPU 11,332, so the full pass would take about 5.5 hours with
  the transformer against 25–30 minutes on ten processes (the full-pass times extrapolated).
- **srsly's msgpack extensions looked up once in the pass** (`b1805b41`): srsly asked its
  registries on every pack and unpack, a third of the main process. The fix took the function
  calls on 4,000 abstracts from 83.6 million to 23.6 million and rebuilding the documents from
  7.1 s to 0.8 s (cProfile on the local machine); on the remote runner the main process went from 95% to
  84% busy, the workers from 60–67% to 78–90%, and the pass from about 285 to 350 abstracts a
  second (+23%). The gain was smaller than the profile's third suggested; the 6 physical cores
  were given as the reason, not measured.
- **Batches of 256 texts:** batches of 1,000 were slower in the same timed test, 10,000
  abstracts on ten workers in about 95 s, about 40 s of it fixed setup.
- **Named entity recognition left out of the pass** (`named_entity_recognition: false`; the
  decision is in the decision agenda, 4.9). It took about 44% of a worker's time: a
  10,000-abstract part took 30 s instead of 44, the 705,283 abstracts about 27 minutes instead
  of 40. For comparison, the last full pass of the earlier corpus (lemma votes with the tagger
  and lemmatizer) read 1,274,029 abstracts, 206 million tokens, in 30 minutes on 10 processes.
- **lingua's candidate languages** (measured on the Mac, 2,000 sentences): 5 languages ran
  9,900 sentences a second, 21 languages 4,300, all 75 1,300 with about 1.2 GB per worker, so
  all 75 were rejected. The list of about 20 made the pass about 4% slower (10% had been
  estimated). The Mac's "about 150 MB" of models was far too low: 19 languages take about
  690 MB on Linux.
- **Stage 2 split three ways** (the spaCy pass, sentence languages, cleaning; the decision is in
  the decision agenda). Estimated beforehand: lingua 10% of the pass (about 1.2 minutes over 10
  processes as its own stage), the patterns and keeping rules 725 cached documents a second in
  one process (about 1.6 minutes over 10), and a pattern change rerunning about 6–7 minutes of
  stages instead of 30, a language setting about 8. Run 3 measured about 9 and 14 minutes.
- **Sentence languages with lingua's multi-threaded methods** (`a3c36a71`): one process and one
  copy of the models instead of spawned workers each with their own. Reading the documents then
  ran on one core, the cause of run 3's 5 min 30 s; the second round went back to workers, each
  with lingua on one core (`b98213a6`).
- **Work metadata fetched with several requests at once** (`9b9a6abb`): one request at a time
  took about 1.5 s; eight threads made about five a second (the free key allows 30), about 40
  minutes in all. Crossref takes 200 DOIs a request (300 make the address too long), three
  requests at once with a contact email, about 500 works a second; PubMed about 100.

### Profile of run 7c (2026-11-15)

py-spy on every process, 236,841 samples. The spaCy pass's main process was its limit: 1,507
CPU seconds in a pass of 1,482 (100% of a core, matching the CPU snapshots), while the ten
workers used 7,663 together, about half of each core. In the main process, tokenizing took 22%:
with `as_tuples=True`, spaCy 3.8's `Language.pipe` makes every `Doc` in the calling process and
`_multiprocessing_pipe` sends it packed with `Doc.to_bytes` (spaCy's source), so the workers
never tokenized. Repair took 21.5%, unpacking the workers' documents (`Doc.from_bytes`) about
12%, the `DocBin` cache about 20%, the glued-word split and the join 4%. In the workers,
tok2vec took 39% and the attribute ruler 30%. The srsly registry lookups that the pass cached
(2026-11-13) still cost 28% of the language stage and 10% of the cleaning workers; the language
stage spent 54% of its time loading cached documents, in one process; near-duplicates spent 29%
of the corpus build making each of 645,542 MinHashes' permutations again (datasketch takes
`permutations` from another MinHash "for faster initialization") and 17% in its default SHA-1
hash; the repeated metadata check was pydantic's JSON validation and gzip.

### First round (2026-11-16): outputs identical, 42.4 to 28.9 minutes

| Change | What the profile showed | Commit |
|---|---|---|
| srsly's msgpack extensions looked up once per process wherever the cache is read | the lookups took 28% of the language stage and 10% of the cleaning workers | `9b0b50ed` |
| One MinHash's permutations reused for every signature | making them again took 29% of the corpus build | `c8caf435` |
| Texts repaired once by the word-repair stage (`data/interim/repaired_texts`, kept out of the DVC store) and sent to spaCy as plain strings | the pass's main process tokenized every text (22%) and repaired it (21.5%) | `06dc5ea1` |
| The works' metadata checked from their ids with Polars | 3 s instead of about 30 | `7f420b83` |

Every stage's outputs had the same hashes as run 7c's (`75797bb3`). Afterwards the pass's main
process was 69% busy and its workers 84%; in the workers the attribute ruler took 30%.

### Second round (2026-11-16)

| Change | What was measured | Commit |
|---|---|---|
| The review flags and the report's sources read from OpenAlex's staging table | pydantic checked every metadata record for fields the table holds: 28 s in the build, 24 in the report, now 1 s and under 1; outputs identical (`f1b73dc9`) | `890fce10` |
| The 13 attribute rules that test the dependency label dropped | only the parser sets it, and the pass leaves the parser out, so they never match; 13% of the ruler's time | `e716cc99` |
| Near-duplicate shingles hashed with MurmurHash3 (`mmh3`) | datasketch's default SHA-1 took 24% of the build; 37 ns per shingle against 295; the signatures change | `6748a688` |
| The glued- and split-word counts as lazy Polars queries | `Series` methods ran on one core; as a query the same steps ran four to eight times faster with the same counts | `8aaee46d` |
| The spaCy pass gives each worker whole parts to annotate and cache | spaCy's `n_process` sent every document back to the main process, which packed it again into the cache: 69% of that process | `610e178a` |
| The attribute ruler's single-token rules found by dictionary lookup | spaCy's matcher tries every rule at every token, about 80 ns a rule; 12.8 µs per token down to 2.6, the same tags, parts of speech, morphology and lemmas on 3,000 abstracts | `deaa283e` |
| Sentence languages detected by part in worker processes | reading the cache and walking the sentences ran in one process, half of the stage | `b98213a6` |
| Near-duplicate signatures made by part in worker processes | shingling and hashing ran in the main process; only the comparison needs an order | `128a89f6` |

The check run (profiled, 2026-11-16) took 19.3 minutes of stages instead of 28.9: the word
repairs 115 s (145), the spaCy pass 657 (942), sentence languages 122 (246), cleaning 211 (214),
the corpus build 51 (157), the report 1 (27). Every output but the corpus build's and the
report's had the same hash as before. The new hash changed 491 near-duplicate decisions of
645,542 (251 works newly marked, 240 no longer), and one work moved into the author cap and one
out: 639,898 abstracts kept instead of 639,909. The changed pairs lie on both sides of the
threshold of 0.8: their exact Jaccard similarity on the same shingles has a median of 0.833 for
the newly marked and 0.818 for the others, seven in ten within 0.05 of the threshold,
from 0.68 to 0.92 at most. MinHash with 128 permutations estimates a similarity of 0.8 with a
standard error of about 0.035, so a new hash moves the pairs near the threshold either way.

In the profile, the spaCy workers used 6,423 CPU seconds, 98% of their ten processes (the first
round's used about 7,950 and the main process about 650 more). The attribute ruler now takes 4.7%
of them; tok2vec's layers about 40%, the project's sentence rules 6.5%, the tokenizer 6.1%. The
pass is limited by its workers alone.

Because a new hash moved decisions near the threshold, and the LSH index tuned for 0.8 proposed
a pair of similarity 0.8 only 40% of the time, near-duplicates are now decided on the exact
Jaccard similarity of candidate pairs from an index tuned for 0.6 (decision agenda 2.5,
`788ca521`). The near-duplicate step took 30 s instead of 17, the build 62 s; 5,709
near-duplicates instead of 5,464, every newly marked pair at an exact similarity of 0.80 or more
(`6cda1e15`).

### Run 8 (2026-11-16)

The lower-case glued words added a count over the corpus to the word repairs: 84 s, so the
stage took 220 s instead of 115 (`abd16663`). The count's candidates (168,146 words) are cut at
every place and the parts checked against spaCy's lemma index; symspellpy segments the words
with no two-part cut.

### The static view and round L1 (2026-11-17)

- **The static view:** 83.4 s for 705,283 documents without the lemma exceptions (R_A), 93.3 s
  with the 3,297 exceptions (R_B). The lookup attribute ruler adds about 10 s over the corpus,
  built once per part on the part's vocab.
- **The target-word check** (`scripts/evidence/target_lemmas.py`, every part's documents taken
  twice, without and with the exceptions): 2 min 34 s on 10 processes.
- **Round L1:** 2,376 cell models (88 cells, three sets of 9 bootstrap models) in 21 min 16 s on
  11 processes, one per field; round S1b trained as many in 22 min 36 s before the co-occurrence
  counting moved to `np.bincount`. The large late-decade cells set the end: the rate fell from
  6.5 models a second in the first two minutes to 2.0 at the end.

## The vector store's encoding

Every usage the rounds and scans need is encoded once with XL-LEXEME (`docs/methods.md`). The
text work runs on the CPU first (the manifest, in parallel by field on 11 processes, about ten
times faster than on the Mac). The same sentences, encoded different ways:

| Setup | Sentences per second | The whole store |
|---|---|---|
| Laptop GPU (Apple M3, full precision) | about 20 | about 25 hours |
| RTX 4070 SUPER, full precision | about 490 | about 60 minutes |
| RTX 4070 SUPER, float16 autocast on its tensor cores | about 1,600 | about 20 minutes |

A short test sentence ran at 775 a second against 490 on the store's real sentences, which is
why the first estimate missed. DeBERTa-v3-large ran at about 900 a second. The gains came from
the hardware and the arithmetic. Of the pipeline changes, batching sentences of similar length
and building the next batch's token ids in worker processes removed idle time between batches,
but added about 5%, because the GPU's arithmetic was the bottleneck, not the tokeniser; that
was measured only after the change was made. Batching by a token budget and writing shards on a
background thread followed for later stores.

## The transformer on target sentences (2026-11-18)

Step 6 may annotate every target sentence with `en_core_web_trf` (agenda 4.9). Measured on the remote runner's
RTX 4070 SUPER over 6,000 real target sentences (`scripts/evidence/transformer_speed.py`,
`transformer_parallel.py`), the pipeline without its parser:

| Setup | Sentences per second |
|---|---|
| Full precision, sentences as found (the shipped config) | about 275 |
| Full precision, sorted by length | about 350 |
| TF32 matrix products, sorted | about 385 |
| Float16 autocast on the tensor cores, sorted | about 420 |
| Float16, sorted, the lookup attribute ruler | about 445 |
| The same on 2 GPU processes | about 700 |
| 3 GPU processes | about 880 |
| 4 GPU processes | about 990 |

- **Float16 is safe here.** Against full precision it changed 5 tags and 4 lemmas in 192,828 tokens,
  and no entity. The curated transformer's `mixed_precision` switch, off in the shipped config,
  becomes `torch.autocast("cuda")` at prediction in thinc's PyTorch shim.
- **It gains little alone (1.2 times), unlike XL-LEXEME (3.3 times),** because the transformer is a
  quarter of the pipeline. Over 3,000 sentences: the entity recognizer 3.45 s, the transformer
  1.93 s (0.65 s of it CPU piece encoding), the attribute ruler 1.41 s, the lemmatizer 0.82 s, the
  tagger 0.09 s. The rest runs on the CPU while the GPU waits.
- **The lookup attribute ruler** (`corpus/attribute_rules.py`) gave the same annotation on all
  34,937 tokens checked and saved a fifth.
- **Sorting by length** saved 15–20%; the batch size (64 to 1,024 documents) changed nothing.
- **Several processes sharing the GPU,** each holding its own model (spaCy warns against
  `n_process` with a GPU model), overlap one process's CPU work with another's GPU work: 4
  processes ran 2.2 times as fast as one, peaking at 7.6 GB of the GPU's 12 with batches of 64
  documents and 128 spans. The GPU stayed about a third busy, so the six physical cores are the
  limit and more processes would add little.
- **The settings kept:** float16, the lookup attribute ruler, sentences sorted by length, 4
  processes. Together about 3.6 times the shipped config.

## The usages stage (2026-11-19)

`interpretant build-usages` over the 88 parts (632,843 kept works, 1.67 million usages), on the remote runner
(i5-12400F: 6 cores, 12 threads; 31 GB; NVMe):

- **Profile of the largest part** (neuroscience 2020, 9,838 works, 40,784 usages; cProfile, which
  about doubles the time): entity recognition 56%, one `ner` call per target sentence (28,694 calls,
  a third of each spent on the call itself); matching 33%, of which `fold` 13.1 million times as the
  phrase matcher folded and spelled every token pair; reading the cache 4%.
- **Two fixes, each checked identical on that part:** sentences go to the recognizer's `pipe` 2,048
  at a time, in batches of 256 (`pipelines/build_usages._EntityBatch`), and the matcher caches each
  text's folded and spelled forms. The part fell from 87 s to 57 s. What remains is the
  recognizer's own decoding (about 60%), real work.
- **Memory.** `import spacy` imports torch and transformers through thinc whenever they are
  installed: 640 MB resident, 340 MB of it private, in every worker. A dict of static entries for
  every work of a part took 270 MB more; reading each work's row when its document comes up cut the
  peak from 1.80 to 1.55 GB a worker, with the same time and table.
- **Scaling** on the 11 parts of the 2000s:

  | Processes | Seconds | Speed-up | CPU idle |
  |---|---|---|---|
  | 1 | 386 | 1.0 | 85% |
  | 3 | 154 | 2.5 | 73% |
  | 6 | 89 | 4.3 | 58% |
  | 12 | 77.5 | 5.0 | 33% |

  The six cores scale; hyperthreads add about 15%. With 11 parts on 12 processes the run ended on
  its largest part alone, so the stage now starts the largest parts first (`map_parts` with each
  part's kept works as its size).
- **The whole stage:** 10 min 19 s before (10 processes), 5 min 58 s after (12 processes, CPU 86%
  busy). At 12 processes free memory touched zero and about 290 MB went to swap, with almost
  nothing read back: 12 is the ceiling.

### Using the remote runner

- **CPU stages run one at a time,** each on 12 processes with the largest parts first: one stage
  fills the CPU, so two at once only split it. Memory caps it at 12 (1.55 GB a worker plus the
  system and page cache).
- **GPU work** runs the transformer in 4 processes sharing the card (about 990 sentences a
  second), which is CPU-bound: a full transformer run gives 4 threads to the GPU processes and
  up to 8 to workers reading and preparing sentences, and keeps other CPU stages off the machine.
- **Runs are chained** in one background script that samples `vmstat` and `nvidia-smi`, so nothing
  waits between steps and each run's resources are on record; `metrics/runs.jsonl` is committed
  after each.
- **Before GPU work,** `nvidia-smi` is checked for other users of the card (the remote runner is also used
  for other work).

## The transformer path of the usages stage (2026-11-19)

The model comparison chose the transformer (`docs/usages_audit.md`), so the stage annotates every
target sentence with `en_core_web_trf`: 1,333,751 sentences. GPU figures come from the remote runner's
Prometheus (15 s samples); the remote runner's card has 11.65 GB, the desktop holds about 1.5 GB.

- **Two failed runs, diagnosed.** With four processes the card filled within two minutes of the GPU
  phase and stayed at its limit; the first out-of-memory failure came early, and because the
  reporting pool did not cancel its queued parts, most later parts failed unseen while the
  progress kept climbing (86% annotated, 5 parts saved). Now a failed part cancels the rest.
- **Where the memory goes** (`scripts/evidence/transformer_memory.py`, one process, batch by batch):
  a batch peaks at about 0.3–0.37 MB per token above the model's 0.46 GB, and PyTorch's cache
  keeps the largest batch's memory reserved. Sentences are sorted by length, so each part ends
  with its longest ones: with batches of 64 documents the worst batch (26,499 tokens, one 3,727-token
  run) peaked at 3.9 GB and left 6.3 GB reserved. Four processes holding such reserves overflow.
- **The fixes:** batches capped by tokens as well as documents; a target sentence over 512 tokens
  read as a window of 256 tokens either side of the target (`windowed` in the table); spaCy's
  `doc_cleaner` dropping the transformer's output after each batch; the cache emptied after each
  part; each process limited to its share of the card after the desktop and every process's CUDA
  context (0.3 GB, outside PyTorch's count); expandable segments.

  | Token cap | Worst batch peak | Reserved | One process on the card |
  |---|---|---|---|
  | 64 documents, no cap | 3.91 GB | 6.29 GB | — |
  | 4,000 | 1.96 GB | 2.31 GB | ~2.6 GB |
  | 2,000 | 1.46 GB | 1.61 GB | 1.90 GB |
  | 1,000 | 0.98 GB | 1.09 GB | 1.33 GB |

  At 1,000 tokens one process is 4% slower than at 2,000 (14,765 against 15,414 tokens a second).
- **Where the time goes** (`scripts/evidence/transformer_time.py`, one process, 21,237 sentences,
  485 a second): the entity recognizer 56% (its transition decisions run on the CPU), the
  transformer 27% (GPU), the lemmatizer 8% and the attribute ruler 4% (CPU), the rest 5%. Each
  process spends about three quarters of its time on one CPU core, so throughput scales with the
  processes sharing the card, until the GPU saturates or memory runs out.
- **Fused attention is not available:** curated-transformers 0.1.1 computes attention by hand; the
  releases with PyTorch's fused attention need spaCy 4, which exists only as development releases.
- **The full runs:**

  | Setting | Annotating | GPU busy | GPU memory peak |
  |---|---|---|---|
  | 5 processes, 2,000 tokens | 15 min 44 s (1,413 sentences a second) | 72% | 9.83 GB |
  | 7 processes, 1,000 tokens | 14 min 20 s | 86% | 10.17 GB |

  Seven processes at 1,000 tokens is the setting kept: the GPU nears saturation and an eighth
  process would leave almost no memory spare. Batch composition shifts float16 results very
  slightly: between the two settings the in-scope count differed by one (1,890,646 against
  1,890,645 of 1,976,843 usages); the first table was overwritten before a row-by-row comparison.
- **The annotation cache** (`catalog/annotation_cache.py`): each target sentence's annotation is kept
  under a hash of its tokens, the model's settings, the spaCy and model package versions, the lemma
  exceptions and a version; each set of settings has its own folder, so a stale one is deleted
  whole. A rerun
  annotates only sentences it has not seen (identical sentences once: 1,566 repeats). Cold, the
  stage takes about 16 minutes and writes 290 MB; warm, the annotation takes 39 s instead of
  14 min 20 s, without the GPU, and the table is identical to the cold run's in every row. A rerun
  after a rule change now takes about 2 minutes 15 seconds, most of it finding the mentions. The
  version is bumped by hand when the annotating code changes; as a guard, the stage reads the cache
  only when asked (`--reuse-cache`), so `dvc repro` and the run of record annotate every sentence
  afresh.

## Planned: reusing unchanged documents

Planned 2026-11-15 (the author), measured first. A full run reannotates every text, while run
7b changed 199 of 705,283. Reading cached documents ran at about 5,000 a second when first
measured (2026-11-13) and at 7,600–13,000 a second on 2026-11-15, writing them at 2,500–4,400 a
second on one process, so copying unchanged documents costs under a minute over 10 processes.
The plan: each cached document keyed by the hash of its repaired text and a fingerprint of the
pipeline (spaCy and model versions, the annotation code, the stage's settings), and only changed
texts annotated, as the vector store reuses vectors by text hash; the same for sentence
languages. A full pass without reuse must give identical documents. Known non-English works need
no rule of their own: their documents are reused while their text is unchanged, and no language
decision is frozen. The plan's other steps, one metadata check and the repaired texts written
once, were done in the first round. The reuse waits until more passes are expected.

## Judging rounds through the API (2026-11-27)

The junk gate's labelled sample (4,600 records, two Sonnet judges; `docs/junk_gate.md`) took about
2 hours of wall time, about 75 minutes of it judging. About 45 minutes would have done.

- **What it took.**
  - Judge A judged the 4,600 in 28 minutes, for $4.51. Its batches of 500 took 6, then 4, then
    under 3 minutes each: the batch API speeds up once a run is under way.
  - Judge B ran after it, since the runner's queue takes one run at a time, in batches of 300. Its
    cap was sized by hand and stopped it at 3,000 of 4,600, and the queued steps after it failed
    until the rest was judged.
  - Run 3's calibration took three judging rounds, one per codebook version, at $0.17 a judge.
- **What would have made it faster:**
  1. **Both judges in one run** (`judge-api --second-out`, added the same evening): about 30
     minutes instead of about 75.
  2. **Caps computed by the code.** A cap is checked against each chunk's worst case
     (`compute_worst_case`: 3 characters a token, every answer at `--max-tokens`). Answers took
     about 80 output tokens against a limit of 4,096, so a limit set from them, before the first
     judge so both judges match, lets bigger chunks fit the same budget. A mode that prints the cap
     a chunk size needs would replace hand arithmetic.
  3. **GPU work first.** The record vectors (`embed_records`) need no labels and could have run
     while the judging waited on the API; on the one-at-a-time queue they wait behind it instead.
  4. **A check before each submission**: a clean checkout, the deployment's options current, and a
     2-item trial of any new kind of run. Five set-up slips (an unregistered deployment, a missing
     output folder, a wrong trial file, a preview's record in the run log, and tests reaching the
     outer repository from a worktree) cost 5 to 20 minutes each.
  5. **A pilot of the codebook** on a dozen known hard cases before the calibration rounds: both
     amendments came from kinds that were known beforehand.
- **Follow-ups:** the cap estimate in `judge-api`; a second work queue for jobs that use none of
  the runner's resources (API judging), so they don't hold GPU jobs back; a pre-submission check
  in `interpretant submit`.

## Decision models over the whole corpus (2026-11-28)

`score-records` scored all 445,687 records behind drawn usages with `d3-2b-16k` (screening,
5 h 19 min) and 24,969 of them with Decider Flash (confirming, 1 h 21 min), on the runner's
Ollama, one request per record.

- **What it ran at.**
  - The screening model read 22 to 24 records a second, Decider about 5.
  - The card sat at its 220 W power limit 99% of the time, 86% busy on average, at 72 °C (77 °C
    peak), with no thermal slowdown. So the throughput is what this card can do: the work reads
    about 850 tokens a record in one pass, compute-bound, not generation.
  - GPU memory peaked at 7.2 GB of 12.9.
  - Ollama's `llama-server` kept about 6 of the 12 cores busy waiting on the GPU, which is harmless
    alone but competes with any CPU stage run beside it.
- **One model on the card at a time.** The night before, `d3-2b-16k` ran at 2 records a second
  instead of 22, because Decider was still loaded and the pair spilled out of the card. The stage
  unloads each model (`keep_alive: 0`) before the next.
- **What would have made it faster:**
  1. **Start a long GPU job the moment its inputs are fixed.** The screening pass needed only the
     records and the question, both fixed at about 03:30. It started at 10:36, after the stage's
     code was written. A scratch script started at 03:30 would have finished by morning.
  2. **A shorter question.** Each request carries the own-prose question's criteria (about 485
     tokens) beside a median record of about 260 tokens of text, and nothing is cached between
     requests: even an exact repeat is no faster. Four versions measured over all 3,980 records of
     L on the runner (`d3-2b-16k`):

     | Criteria | Input tokens | Records a second | AUC against Claude's labels |
     |---|---|---|---|
     | the codebook's, as used | 855 | 20.6 | 0.986 |
     | condensed (one sentence each side) | 512 | 30.4 | 0.988 |
     | minimal (a one-line gist each side) | 404 | 35.7 | 0.985 |
     | none (instructions only) | 370 | 38.0 | 0.945 |

     A short gist keeps the accuracy and cuts the screening pass from about 5.3 hours to about 3.
     Dropping the criteria costs 4 points of AUC. Each request also carries about 25 ms of fixed
     overhead (HTTP and scheduling), which bounds the gain. The same test on the Mac's engine gave
     the same accuracies with larger speed-ups (2.4× for the minimal version), since that engine
     is slower per token. The gate keeps its frozen question, because step 8's top-ups must use the
     same one.
  3. **Batching would add little.** Ollama's decision endpoint takes one state per request and has
     no batch mode. The card is already compute-bound, so a batching server would mostly fill the
     14% of idle time. A second Ollama server on the card gained 9%.
  4. **A run Grafana can see from the start.** Progress reaches the dashboard through each run's
     Prefect progress artifact, which named job flows publish and `submit command`/`repro` runs
     don't, and a progress label must contain no colon. Two restarts to get there cost about
     10 minutes; the stage resumed from its saved parts each time.
- **Not to repeat:** a plain `dvc repro` of a stage added after the locked run rebuilt upstream
  stages, because every stage depends on `catalog/config.py`. A new stage runs with
  `dvc repro --single-item`.
- **Follow-ups:** a progress artifact for `submit command` runs; a `num_thread` setting for the
  decision-model variants, to stop Ollama spinning six cores while it waits.

## Measured and not adopted

- **Moving the row-building into the spaCy workers** (2026-11-13): the same time with or
  without it, against a guess of 30–40% faster.
- **Splitting the attribute ruler's `IN` tests into exact values** made it slower (14.3 µs per
  token against 12.9): the matcher's cost is per rule, not per Python call.
- **Polars' streaming engine for the string steps written eagerly** gained nothing: an eager
  `select` already runs in parallel. The gain came from replacing `Series` methods.
- **Skipping works before the pass** would save at most 9% of it, the share of works dropped at
  all, and most drops need the pass's sentences.

## Open candidates

- **The worker count.** With the pass's main process idle, 11 or 12 workers may help, or not, on
  6 physical cores; a timed test on part of the corpus decides.
- **The sentence rules**, the project's own component, take 6.5% of the pass's workers.
- **The cleaning patterns**, now the slowest stage after the pass (211 s, 67% of its workers in
  spaCy's span ruler). The first-token regular expressions (URLs, DOIs, LaTeX, spam) take
  42% of the cleaning ruler's time: 6.0 µs per token, 3.5 without them; the `IN` tests and the
  quantifiers cost 1.2 to 1.7 µs more. A faster form must keep every match the same.
- **tok2vec**, 36 to 39% of the pass's worker time, is the model itself; nothing found to change.
- **The word-repair stage** sends every text to its workers and back three times, once per step.
- **Reusing unchanged documents** (above).
- **`DocBin.add`** walks every token in Python to collect strings, now in the pass's workers.
- **The run log's worker memory:** the largest worker's peak equals the main process's in every
  record, so the measurement needs fixing before worker memory can be read from it.
