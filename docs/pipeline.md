# Pipeline

One section per phase that introduces a stage. Diagrams are Mermaid (rendered by GitHub).

## P2 · Validation split

Reference: `src/testset.py`, `src/labels.py` and `src/evaluate.py` of `otto-de/recsys-dataset`. The split follows the logic of the official `testset.py`, run on 7 days. Built by `otto.data.split.build_split()` (notebook `02b_validation_split`).

### Rules

| Step | Rule |
|---|---|
| Cut | `split_ts = ts_max - 7 days`, with `ts_max` the last event of train (2022-08-28 21:59:59 UTC), so `split_ts` is 2022-08-21 21:59:59 UTC. |
| Train period | Sessions whose first event is `<= split_ts`, trimmed to events with `ts < split_ts`; kept if at least 2 events remain. |
| Validation sessions | Sessions whose first event is `> split_ts`, kept whole. |
| Cold-start filter | Events of validation sessions whose `aid` is absent from the train period are dropped; a session with fewer than 2 events is dropped. |
| Truncation | For a session of `n` events, a cut `k` is drawn uniformly in `[1, n-1]`. Input = first `k` events. |
| Labels | clicks: `aid` of the next click after event `k` (if any). carts / orders: distinct `aid` carted / ordered after event `k` (if any). |
| Randomness | Cut and sampling come from a hash of the session id (SplitMix64, fixed seed), so they do not depend on chunking or on each other. |
| Sampled mode | `iter_split(name, fraction)` keeps the sessions whose hash is below `fraction`. The cut is computed for all sessions before sampling. |

### Files (`data/processed/split/`, gitignored)

| Folder | Content |
|---|---|
| `train_period/` | Events (`session, aid, ts, type`) of the train period. |
| `val_input/` | Truncated validation sessions (same schema). |
| `val_labels/` | Long table `session, type, aid` (type 0 = next click, 1 = carts, 2 = orders). |

Part `i` of `val_input` and `val_labels` come from part `i` of the train parquet.

### Metric

`score = 0.10 * R_clicks + 0.30 * R_carts + 0.60 * R_orders` (`otto.evaluation.metrics`), on the first 20 predictions of each session and type.

- clicks: hit if the label is among the 20 predictions; denominator = sessions with a click label.
- carts / orders: hits = distinct predicted aids that are in the label set; denominator = sum of `min(20, |label set|)`.
- A session without a label for a type does not count for that type. A missing prediction counts as 0.

### Time split

```mermaid
gantt
    title Time split (UTC, cut at 2022-08-21 21:59:59)
    dateFormat YYYY-MM-DD HH:mm
    axisFormat %m-%d
    section Kaggle train.jsonl (4 weeks)
    Train period (3 weeks)          :a1, 2022-07-31 22:00, 2022-08-21 22:00
    Validation week (full sessions) :a2, 2022-08-21 22:00, 2022-08-28 22:00
    section Kaggle test.jsonl
    Test week (truncated sessions)  :a3, 2022-08-28 22:00, 2022-09-04 22:00
```

### Split flow

```mermaid
flowchart TD
    A["train parquet (4 weeks)"] --> B{"first event ts > split_ts ?"}
    B -- "no" --> C["trim events to ts < split_ts, keep if 2+ events"]
    C --> T["train period"]
    T --> I["train aid set"]
    B -- "yes" --> D["full validation session"]
    D --> F["drop events with aid not in train aid set, keep if 2+ events"]
    I --> F
    F --> G["random cut k in 1..n-1"]
    G --> H["val_input: first k events"]
    G --> L["val_labels: next click, carts and orders after k"]
```

### Differences with the official scripts

| Official | Ours | Why |
|---|---|---|
| `ts` in milliseconds | `ts` in seconds | Data format chosen in P1; only sessions at the cut second can differ |
| Python `random`, seed 42, state shared across sessions | Hash of the session id, seed 42 | Same result whatever the chunking; the official files are not reproduced bit for bit |
| `if labels['clicks']` (aid 0 is never a click label) | `is not None` | aid 0 is one item among 1.86M |
| `--days` default 2 | 7 | The competition test set is the week after 4 weeks of train |
| Labels as JSON sets | Long parquet table | Memory and speed |

## P3 · Baselines and co-visitation

Built by `otto.candidates.baselines`, `otto.candidates.covisitation` and `otto.data.submission` (notebook `03_covisitation`). Same code for validation (`val`: history = train period, input = `val_input`) and test (`test`: history = full train, input = `test.jsonl`).

### Rules

| Part | Rule |
|---|---|
| Popularity | Event counts per type (clicks, carts, orders) over all history and over its last 7 days; top 20 aids per type. |
| Last interactions | Distinct aids of the session, most recent first, at most 20. |
| Co-visitation pairs | Last 20 events of each session; two different aids less than 24 h apart form a pair, counted in both directions; top 40 neighbours kept per aid. |
| Co-visitation candidates | Neighbours of the last 10 distinct aids of the session, counts weighted by `1 / (1 + rank)` (rank 0 = most recent), summed per aid. |
| Fill | Sources in priority order (last interactions, co-visitation, popularity of the type), duplicates removed, first 20 kept. |
| Leakage | Matrix and popularity use only the history parts; a session is predicted from its own input events only. |
| Submission | Header `session_type,labels`, 20 aids per row, same rows as `sample_submission.csv` (checked by `check_submission`). |

### Baseline flow

```mermaid
flowchart TD
    H["history events (train period in val, full train in test)"] --> P["popularity per type: all history, last 7 days"]
    H --> C["co-visitation matrix: top 40 neighbours per aid"]
    I["session input events (val_input or test)"] --> L["last distinct aids, most recent first"]
    I --> V["neighbours of the last 10 aids, weighted sum"]
    C --> V
    L --> F["fill to 20: last, then co-visitation, then popularity"]
    V --> F
    P --> F
    F --> R["predictions: session, type, aid"]
    R --> E["local score (val)"]
    R --> S["submission csv (test)"]
```

## P4 · Candidate generation (step 1)

Built by `otto.candidates.visited`, `otto.candidates.covisit_weighted`, `otto.candidates.pool` and measured by `otto.evaluation.candidate_recall` (notebook `04_candidates`). Same history rules as P3 (matrices from the train period in validation, from the full train in test). Weights are experimental starting values.

### Rules

| Part | Rule |
|---|---|
| Visited aids | Distinct aids of the session; score = sum over its events of `type weight / (1 + events since)`, type weights click 1, cart 6, order 3. |
| Co-visitation pairs | Last 20 events of each session; two different aids less than 24 h apart form a pair, both directions; top `K` neighbours kept per aid (`K` = 100 first, then 200 if memory allows). |
| Weight `period` | Pair weight `1 + 3 * age`, with `age` in [0, 1] growing over the 21 days before the end of the history (time of the later event). |
| Weight `type` | Pair weight of `x -> y` = type weight of the event of `y` (click 1, cart 6, order 3). |
| Co-visitation candidates | Neighbours of the last 20 distinct aids of the session, weights times `1 / (1 + rank)`, summed per aid, best first. |
| Popularity fill | Top aids over the three event types in the last 7 days of the history, appended after all other sources. |
| Merge | Sources interleaved by rank (all rank 0, then all rank 1, ...), duplicates removed, fill last, first `N` kept. One list per session, used for the three types. |
| Recall@N | `hits / total labels` per type, no cap at 20, hits counted at each rank of the merged list; `total` weights 0.1 / 0.3 / 0.6. |
| Leakage | Matrices use only history parts; a session is scored from its own input events only; tests check that future aids and later events never enter the candidates. |

### Candidate flow

```mermaid
flowchart TD
    H["history events (train period in val)"] --> M1["co-visitation matrix: period weights, top K"]
    H --> M2["co-visitation matrix: type weights, top K"]
    H --> P["popularity, last 7 days"]
    I["session input events"] --> V["visited aids, ranked"]
    I --> C1["neighbours of the last 20 aids (period)"]
    I --> C2["neighbours of the last 20 aids (type)"]
    M1 --> C1
    M2 --> C2
    V --> G["merge: interleave by rank, dedup"]
    C1 --> G
    C2 --> G
    G --> F["popularity fill, keep N"]
    P --> F
    F --> R["Recall@N per source and type"]
```

## P4 · NN retriever (step 2)

Built by `otto.models.nn_data`, `otto.models.nn_model` and `otto.candidates.nn` (notebook `05_nn_candidates`). All hyper-parameters are experimental starting values.

### Rules

| Part | Rule |
|---|---|
| Training sessions | Train period only (validation week excluded; checked in the notebook). A deterministic share of sessions (hash of the session id). |
| Training pair | Random cut `k` in `[1, n-1]` (own hash salt, independent of the validation cut). Input = the last 20 events before the cut; positives = the first 5 distinct aids among the 20 events after the cut, any event type. |
| Model input | Per event: aid embedding (64), type embedding (8), sin and cos of the hour of day, log1p of the gap to the previous event. Padding on the left, masked. |
| Model | Aid embeddings shared by input and targets. MLP (20 x 75 -> 256 -> 64), L2-normalised session vector. No target type: one list for the three event types. |
| Loss | Per session one random positive per step; candidates = the positives of the batch + 4096 random aids; cross-entropy of cosine / 0.05. Copies of the positive among the candidates are masked. |
| Training | Adam, lr 1e-3, batch 2048, fp32, time-boxed (`MAX_MINUTES`). |
| Inference | Session vector against the unit vectors of all aids (fp16, on the GPU), top N by cosine. Same featurisation as training (`session_inputs`). |
| Merge | Measured as a source in three ways (interleaved, as fill after the other sources, absent). Decision: not in the pool (no gain at equal budget); its cosine is a ranker feature in P5. |

### NN flow

```mermaid
flowchart TD
    T["train period sessions"] --> C["random cut k"]
    C --> X["input: last 20 events before k"]
    C --> Y["positives: first 5 distinct aids after k"]
    X --> M["MLP -> session vector"]
    E["shared aid embeddings"] --> M
    Y --> E
    M --> L["cosine / 0.05, in-batch + random negatives"]
    E --> L
    I["session input events (val_input or test)"] --> M
    M --> K["top N aids by cosine"]
    K --> R["Recall@N, ranker feature (P5)"]
```

## P5 · Features and labels

Built by `otto.features` (`session`, `session_aid`, `aid`, `nn_cosine`, `build`, `labels`, `dataset`) and `otto.candidates.pool` (notebook `06_features`). Same history rules as P3 and P4: everything comes from the train period and from the input events of the session itself. Parameters are experimental starting values.

### Rules

| Part | Rule |
|---|---|
| Ranker sessions | Validation-week sessions, split by a hash with its own salt (`RANKER_SALT`): ranker-train 20%, ranker-eval 10%, disjoint. `scale` keeps nested subsets for fast iteration. |
| Pool | Visited aids and the two co-visitation lists (`period`, `type`), interleaved by rank, duplicates removed, up to 200 per session. No popularity fill. |
| Pool columns | Position in the pool and, per source, the rank and the score (NaN when the source lacks the aid); scores are divided by the best score of the session. |
| Session x aid | Counts of clicks, carts, orders of the aid in the session, events since the last occurrence, age of the first and of the last occurrence. |
| Aid | From the history only: popularity percentiles (all, last day, last 7 days, carts, orders), cart and order shares, recent trend. Normalised, so a longer history does not shift them. |
| Session | Length, distinct aids, duplication rate, events per type, duration, gap between the last two events, hour and type of the last event. |
| NN cosine | Cosine between the session vector and the aid vector for every pool row (the NN of P4, trained on the train period). |
| Labels | Per type: the aid is a label of the session (`y_<type>`), and the session has a label of that type (`has_<type>`). |
| ranker-eval | Every candidate, labels of the three types, no sampling. |
| ranker-train | One table per type: sessions with a label of that type, every positive, negatives kept with probability 5% / 25% / 40% (hash of session and aid), column `label`. |
| Leakage | One test per feature family: features use only the given events and history; unrelated sessions or later events never change them. |

### Feature flow

```mermaid
flowchart TD
    H["history = train period"] --> M["co-visitation matrices (period, type)"]
    H --> A["aid statistics"]
    H --> N["NN (trained on the train period)"]
    V["ranker sessions: val_input, cut at random"] --> P["pool: visited + co-visitation, up to 200"]
    M --> P
    P --> F["features per (session, aid)"]
    V --> F
    A --> F
    N --> F
    F --> E["ranker-eval: all candidates + labels"]
    F --> T["ranker-train: sampled negatives, one table per type"]
    L["val_labels"] --> E
    L --> T
```


## P6 · Ranker training

Built by `otto.models.ranker_data`, `otto.models.ranker` and `otto.evaluation.ranker_eval` (notebook `07_train_ranker`). Parameters are experimental starting values.

### Rules

| Part | Rule |
|---|---|
| Sessions | ranker-train (20%) fits the rankers; ranker-eval (10%) is split by the same hash in two halves: `eval_dev` (ablation and all decisions) and `eval_final` (final score, computed once). |
| Training tables | `features/train_<type>`: one model per type, group = session, binary `label`; negatives were sampled in P5 (5% / 25% / 40%). |
| Internal validation | 10% of the sessions of each train table (own hash salt, `SEED + 400`) for early stopping (NDCG@20, 50 rounds); never ranker-eval. |
| Model | LightGBM `LGBMRanker` (lambdarank, 63 leaves, lr 0.05, 1000 trees max, subsample and column sample 0.8) on CPU, or XGBoost `XGBRanker` (rank:ndcg, depth 7) on GPU; chosen by a benchmark on a sample of `train_orders`. |
| Scoring | Per part of `features/eval`: scores of the 3 models, top 20 per session and type (ties: smaller aid first), sessions with fewer than 20 candidates padded with popular aids (last 7 days of the train period). |
| Recall | Hits from the predictions, denominators from `val_labels` of the same sessions (sum of min(20, labels)); hits and totals summed over parts. |
| Sanity check | The pool order (`pool_rank`) scored from `features/eval` equals `validation.score` on the same pool generated from `val_input`. |
| Ablation | Orders model retrained without the `period` features, the `type` features, or the NN cosine; paired Recall@20 of orders on `eval_dev`, bootstrap interval over sessions. |
| Baseline | P3 baseline recomputed on `eval_dev` and `eval_final` (the P3 score covers all validation sessions). |

### Evaluation flow

```mermaid
flowchart TD
    T["features/train_type (P5)"] --> S["fit set / internal set by session hash"]
    S --> M["ranker per type: early stopping on the internal set"]
    E["features/eval (P5)"] --> R["keep sessions of eval_dev or eval_final"]
    M --> P["scores per part"]
    R --> P
    P --> K["top 20 per session and type, padded with popular aids"]
    L["val_labels of the same sessions"] --> H["hits and denominators"]
    K --> H
    H --> W["weighted Recall@20"]
```

## P7 · Ranker variants (experimental)

Built by `otto.models.ranker_variants` (notebook `07b_ranker_variants`). Same candidates and features as P6; only the ranker changes, compared on `eval_dev`, the chosen variant read once on `eval_final`.

| Variant | Rule |
|---|---|
| `single` | P6: one LGBMRanker per type. |
| `ensemble` | Three LGBMRankers per type (different leaves, leaf size, column sample, seed); raw scores averaged. |
| `stacked` | One ranker for the three types: the three train tables stacked, feature `target_type`, group = (session, type), internal set split by the original session. |
| `stacked_gain` | `stacked` with ranking gains clicks 1 / carts 3 / orders 6. |

A variant is kept only if it beats `single` by more than the noise of `eval_dev` (about 0.001 weighted).

## P8 · Inference and submission

Built by `otto.models.inference` (notebook `08_blend_submit`). The same code runs in `val` mode (history = train period, input = `val_input`) and in `test` mode (history = full train, input = `test.jsonl`).

| Part | Rule |
|---|---|
| History | Aid statistics, popular aids and the two co-visitation matrices from the history of the mode (matrices saved as `covisit_<scheme>_<mode>.npz`, built if missing). |
| NN | The model of P4, unchanged; the cosine keeps the distribution the ranker saw. |
| Chunks | 20,000 whole sessions: pool (visited + co-visitation, no popularity fill) → features → scores → top 20 per session and type → padded with popular aids. |
| Leakage | A session is predicted from its own input events and from the history only; predictions do not depend on the chunking (tested). |
| Check | In val mode, predictions from `val_input` on 5% of `eval_dev` give the score of the stored `features/eval`. |
| Submission | Header `session_type,labels`, 20 aids per row, rows checked against `sample_submission.csv`; written chunk by chunk. |

```mermaid
flowchart TD
    H["history: train period (val) or full train (test)"] --> M["co-visitation matrices, aid statistics, popular aids"]
    I["input events: val_input or test.jsonl"] --> C["chunk of 20,000 sessions"]
    M --> P["pool: visited + co-visitation"]
    C --> P
    P --> F["features (P5) + NN cosine"]
    F --> S["rankers (P6 / P7) -> top 20 per session and type"]
    S --> D["padding with popular aids"]
    D --> V["score (val) or submission csv (test)"]
```
