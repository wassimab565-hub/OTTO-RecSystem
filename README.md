<p align="center">
  <img src="docs/figures/header.png" alt="OTTO – Multi-Objective Recommender System" width="720">
</p>

# OTTO – Multi-Objective Recommender System

A session-based recommender for the [Kaggle OTTO competition](https://www.kaggle.com/competitions/otto-recommender-system), built as a laptop-scale approximation of the **1st place solution** (mrkmakr): candidate generation → feature engineering → one LightGBM ranker per event type.

Academic project (Master WISD, Web Mining module, FSDM) and portfolio project. For each session, the model predicts up to 20 items for each of **clicks**, **carts** and **orders**.

| | |
|---|---|
| Task | Given the first events of a session, predict the next click and the items that will be carted / ordered afterwards |
| Metric | `0.10 · R_clicks + 0.30 · R_carts + 0.60 · R_orders` (Recall@20 per type) |
| Data | 12.9M train sessions, 216.7M events, 1.86M items, collaborative filtering only (no item features) |
| Hardware | One Windows laptop: 16 GB RAM, RTX 5060 Laptop GPU (8 GB), Python 3.12 |

## Results

Kaggle late submissions (the competition is closed; scores are from the Kaggle dashboard):

| Submission | Public | Private |
|---|---|---|
| Co-visitation baseline (P3) | 0.55931 | 0.55884 |
| **Candidates + LightGBM rankers (P8)** | **0.57843** | **0.57865** |
| 1st place (reference, not ours) | – | 0.604 |

![Kaggle submissions](docs/figures/kaggle_submissions.png)

Local validation (weighted Recall@20, see [Validation](#validation-design)). Baseline and ranker are always compared on the **same sessions**:

| Sessions | Model | Clicks | Carts | Orders | Weighted |
|---|---|---|---|---|---|
| all validation sessions (1.78M) | baseline (P3) | 0.5064 | 0.3995 | 0.6272 | 0.5468 |
| `eval_final` (about 89k) | baseline | 0.5041 | 0.3984 | 0.6227 | 0.5435 |
| `eval_final` | **ranker** | **0.5133** | **0.4123** | **0.6486** | **0.5642** |
| `eval_dev` (about 89k) | baseline | 0.5062 | 0.4040 | 0.6355 | 0.5531 |
| `eval_dev` | ranker | 0.5160 | 0.4164 | 0.6617 | 0.5735 |

- The ranker gains about **+0.020** over the baseline both locally and on the Kaggle private score. The local gain (+0.0207 on `eval_final`) and the Kaggle gain (+0.0198 private) agree.
- Absolute local scores of different session subsets differ by about 0.009 (`eval_dev` vs `eval_final`): compare models on the same sessions, not scores across subsets.
- The 1st place reports a local weighted Recall@20 of 0.5884 on its own validation set (clicks 0.5566, carts 0.4364, orders 0.6696); it is not comparable to ours to the third decimal.

All numbers in detail: [`docs/results.md`](docs/results.md). Experiments and decisions, phase by phase: [`docs/experiment_log.md`](docs/experiment_log.md).

## Pipeline

```mermaid
flowchart LR
    A["Raw data<br/>train.jsonl, test.jsonl"] --> B["Parquet<br/>int32, chunks of 1M sessions"]
    B --> C["Validation split<br/>(official testset.py logic)"]
    C --> D["Candidate generation<br/>visited + 2 co-visitation lists"]
    D --> E["Features<br/>32 per session x item"]
    N["NN retriever<br/>session vector vs item vectors"] --> E
    E --> F["LightGBM ranker<br/>one per type"]
    F --> G["Top 20 per session and type<br/>+ padding with popular items"]
    G --> H["Local score / Kaggle submission"]
```

Every stage is built **only from data available before the truncation point** (no leakage), and the same code runs in `val` mode (history = train period) and `test` mode (history = full train).

### 1. Data preparation (P1)

`train.jsonl` (11.3 GB) is converted to parquet in chunks of 1M sessions (`session`, `aid`, `ts` in seconds, `type` as int8: 0 clicks, 1 carts, 2 orders). A session never spans two parts and the original event order is kept. Counts match the official statistics exactly. `test.jsonl` holds **truncated** sessions (6.9M events, mean 4.14 events per session).

### 2. Validation split (P2)

Follows the logic of the official `testset.py`, run on 7 days: the last week of train becomes a validation week whose sessions are truncated at a random point; the items that follow (next click, carted and ordered items) are the labels. Details and the differences with the official scripts are in [`docs/pipeline.md`](docs/pipeline.md).

### 3. Baselines (P3)

Popularity, last interactions and co-visitation, then a first Kaggle submission to test the whole test-mode path.

| Baseline | Clicks | Carts | Orders | Weighted |
|---|---|---|---|---|
| popularity (last 7 days) | 0.0075 | 0.0071 | 0.0071 | 0.0071 |
| last interactions + popularity | 0.3255 | 0.3106 | 0.5761 | 0.4714 |
| co-visitation + popularity | 0.2560 | 0.1681 | 0.1823 | 0.1854 |
| **last + co-visitation + popularity** | 0.5064 | 0.3995 | 0.6272 | **0.5468** |

### 4. Candidate generation (P4)

Stage 1 reduces 1.86M items to at most 200 candidates per session, merged in one list used for the three types (as the 1st place). Sources:

| Source | Idea |
|---|---|
| `visited` | Items already seen in the session, scored by event type weight and recency |
| co-visitation `period` | Pairs of items seen together in a session (last 20 events, less than 24 h apart); recent pairs weigh more |
| co-visitation `type` | Same pairs, weighted by the event type of the neighbour (click 1, cart 6, order 3) |
| NN retriever | Small neural network (MLP over the last 20 events: item, type, hour, time gap) giving a session vector; cosine similarity with all item vectors; shared item embeddings; contrastive loss with in-batch and random negatives |

Candidate Recall@N (all event types, 10% sample of validation sessions; an upper bound for the ranker, not Recall@20):

| Source | @20 | @50 | @100 | @200 |
|---|---|---|---|---|
| visited | 0.4753 | 0.4797 | 0.4802 | 0.4802 |
| co-visitation `period` | 0.1816 | 0.2643 | 0.3218 | 0.3796 |
| co-visitation `type` | 0.1876 | 0.2667 | 0.3227 | 0.3779 |
| NN alone | 0.3157 | 0.3328 | 0.3467 | 0.3594 |
| merged pool | 0.5405 | 0.5942 | 0.6234 | 0.6484 |

Findings: the NN adds no recall to the merged pool at equal budget (0.6484 without it, 0.6482 as fill, 0.6317 interleaved), so it is **not a pool source but a ranker feature** (its cosine). A popularity fill took 22% of the slots for under 0.4% of the hits, so the final pool has none (about 155 candidates per session on average, 200 at most).

![Candidate recall](docs/figures/candidate_recall.png)

### 5. Features and labels (P5)

32 features per (session, item) row, all normalised (ranks, percentiles, shares, ratios) so that 3 weeks of history in validation and 4 in test give comparable values:

| Family | Content |
|---|---|
| pool (7) | position in the pool; rank and score ratio of the item in each source |
| session x item (6) | counts of clicks / carts / orders of the item in the session, events since its last occurrence, age of the first and last occurrence |
| item (8) | popularity percentiles (all history, last day, last 7 days, carts, orders), cart and order shares, 7-day trend |
| session (10) | length, distinct items, duplication rate, events per type, duration, gap between the last two events, hour and type of the last event |
| NN cosine (1) | cosine between the session vector and the item vector |

Labels are built per type. Negatives are sampled by a hash of (session, item) at 5% / 25% / 40% (clicks / carts / orders), only inside sessions that have a label of that type; the evaluation tables keep every candidate.

### 6. Rankers (P6)

One **LightGBM `LGBMRanker`** per type (lambdarank, group = session, 63 leaves, learning rate 0.05, up to 1000 trees, early stopping on an internal validation set of 10% of the training sessions). A benchmark on a sample of `train_orders` compared LightGBM (CPU) with XGBoost (GPU):

| | Time | Best iteration | NDCG@20 (internal set) |
|---|---|---|---|
| LightGBM CPU | 6 s | 197 | 0.8766 |
| XGBoost GPU | 10 s | 182 | 0.8761 |

The faster backend won (difference under 0.001 NDCG). Training the three final models takes about 12 s each.

**Ablation** (orders model, `eval_dev`, paired comparison with a 95% bootstrap interval over sessions). 0.001 of the weighted score corresponds to about 0.0017 of the orders recall:

| Removed from the features | Δ orders recall | 95% interval | Δ weighted |
|---|---|---|---|
| co-visitation `period` features | −0.0001 | [−0.0012, 0.0009] | −0.0001 |
| co-visitation `type` features | −0.0005 | [−0.0017, 0.0008] | −0.0003 |
| NN cosine | −0.0012 | [−0.0023, −0.0001] | −0.0007 |

Each feature group is individually below the decision threshold (the two co-visitation groups are redundant with each other); removing a matrix from the **pool** would also remove candidates, so both matrices are kept. Gain importance by family (share of the total gain): for orders, `visited` 0.77; for carts, `pool` 0.46 and `visited` 0.35; for clicks, `pool` 0.50 and co-visitation `period` 0.18 (`docs/ranker_importance.csv`).

![Feature importance](docs/figures/ranker_importance.png)

### 7. Variants (P7, experimental)

Compared with the single models on the same `eval_dev` sessions:

| Variant | Clicks | Carts | Orders | Weighted |
|---|---|---|---|---|
| single (kept) | 0.5160 | 0.4164 | 0.6617 | 0.5735 |
| ensemble (3 LGBMRankers per type, averaged) | 0.5166 | 0.4170 | 0.6618 | 0.5739 |
| one ranker for the three types | 0.5159 | 0.4162 | 0.6603 | 0.5726 |

None beats the single models by more than the noise (about 0.001); the ensemble would triple the inference cost for +0.0004. A "ranking gains" variant turned out to be identical to the one-ranker variant by construction (labels inside one group all share one type) and carries no information.

### 8. Inference and submission (P8)

The test-mode pipeline processes chunks of 20,000 sessions: pool → features → scores → top 20 per session and type, padded with popular items when a session has fewer than 20 candidates. Matrices and item statistics are rebuilt from the full 4-week train; the NN of P4 is reused unchanged so that its cosine keeps the distribution the ranker saw. Predictions do not depend on the chunking (tested). Before the real run, predictions rebuilt from `val_input` were checked against the scores computed from the stored features (identical to four decimals). The full test set (1.67M sessions, 5,015,409 submission rows) took about **36 minutes**, with a peak of 8.3 GB of RAM.

## Validation design

```mermaid
flowchart TD
    T["Train: 4 weeks"] --> S{"first event of the session<br/>after the cut (last 7 days)?"}
    S -- "no" --> P["Train period (3 weeks)<br/>events before the cut"]
    S -- "yes" --> V["Validation sessions<br/>random cut k in 1..n-1"]
    P --> H["History: matrices, item statistics, NN"]
    V --> I["val_input: first k events"]
    V --> L["val_labels: next click, carts, orders"]
    I --> R["Validation sessions are split by a hash"]
    R --> R1["ranker-train 20%"]
    R --> R2["eval_dev 5%: ablation and decisions"]
    R --> R3["eval_final 5%: final score, read once"]
```

- All randomness (validation cut, session sampling, ranker split, negative sampling, internal validation) comes from a **hash of the session id** (SplitMix64, fixed seeds), so results do not depend on chunking or on each other.
- Matrices, popularity, item statistics and the NN come from the train period only; the ranker is trained on validation-week sessions whose features were built from the train period, in the same setup as the test week. No session used to train the ranker was used to build its features.
- The local score uses `eval_dev` for every decision and `eval_final` only for the reported number. The two halves of ranker-eval are disjoint from the ranker-train sessions; about 70% of the validation sessions are not used by the ranker.
- Recall denominators come from `val_labels` of the same sessions (sum of min(20, labels) per session and type); hits and totals are summed over chunks (recalls are never averaged).
- Leakage tests exist for every candidate source and every feature family (removing later events or unrelated sessions never changes the output).

## Comparison with the 1st place solution

| Part | 1st place | This project |
|---|---|---|
| Candidates | visited items, several co-visitation matrices (multi-hop), several NN versions; about 1200 per session | visited items, 2 weighted co-visitation lists, no popularity fill; at most 200 per session (155 on average) |
| NN | MLP or transformer, several future items as positives, hour / day embeddings | one small MLP, up to 5 future items as positives, sin / cos of the hour; used as a ranker feature |
| Features | about 200, about 100 kept per target | 32 (same families) |
| Ranker | ensemble of 9 LGBMRankers | one LGBMRanker per type (the ensemble gave +0.0004) |
| Negative sampling | clicks 5%, carts 25%, orders 40% | same rates |
| Training data | 256 GB RAM, about 35 GB per target | 16 GB RAM, 20% of the validation sessions |
| Private LB | 0.604 | 0.57865 |

The gap (about 0.025) is consistent with fewer candidates and features, but this project did not measure which part accounts for it.

## Repository structure

```
otto-recsys/
├── README.md
├── LICENSE
├── requirements.txt
├── docs/
│   ├── pipeline.md             # rules and Mermaid diagram of every phase
│   ├── results.md              # all measured results
│   ├── experiment_log.md       # experiments and decisions, phase by phase
│   ├── ranker_importance.csv   # gain importance per feature and type
│   └── figures/                # header, EDA, recall curves, NN loss, importance, Kaggle screenshot
├── notebooks/                  # the readable pipeline, numbered in run order
├── src/otto/
│   ├── config.py               # paths, seeds, salts, ranker split shares
│   ├── data/                   # jsonl -> parquet, loading, validation split, submission
│   ├── candidates/             # baselines, co-visitation, visited items, pool merge, NN retrieval
│   ├── features/               # session, session x item, item, NN cosine, labels, dataset builder
│   ├── models/                 # NN, ranker data / training, variants, inference
│   └── evaluation/             # metric, validation, candidate recall, ranker evaluation
├── tests/                      # 112 tests (metric, split, leakage, features, ranker, inference)
├── data/                       # raw, interim, processed (gitignored)
└── outputs/                    # models, predictions, submissions (gitignored)
```

Main modules:

| Module | Role |
|---|---|
| `data/split.py` | validation split, hash-based sampling, ranker roles (`train`, `eval`, `eval_dev`, `eval_final`) |
| `candidates/covisit_weighted.py` | weighted co-visitation matrices (`period`, `type`), built in aid ranges to limit memory |
| `candidates/pool.py` | merge of the sources by rank, per-source rank and score columns |
| `models/nn_model.py`, `candidates/nn.py` | NN retriever: training and top-N by cosine |
| `features/build.py`, `features/dataset.py` | features of every pool row; ranker-train and ranker-eval tables |
| `models/ranker.py`, `models/ranker_data.py` | LightGBM / XGBoost training, early stopping, importance, NDCG |
| `evaluation/ranker_eval.py` | top 20 per session and type, padding, recall from features, paired bootstrap |
| `models/inference.py` | the whole pipeline chunk by chunk for validation and test |

### Notebooks (run order)

| Notebook | Content | Peak RAM measured |
|---|---|---|
| `00_setup` | unzip and check the raw files | – |
| `02_data_preparation` | jsonl → parquet, check against the official statistics | 3.3 GB |
| `01_eda` | data exploration (run after 02) | – |
| `02b_validation_split` | build and check the validation split | 3.2 GB |
| `03_covisitation` | baselines, co-visitation, first Kaggle submission | 5.9 GB |
| `04_candidates` | candidate sources and Recall@N | 8.3 GB |
| `05_nn_candidates` | NN retriever, time-boxed training (15 min on the GPU) | 8.1 GB |
| `06_features` | features and labels for the ranker sessions | 8.4 GB |
| `07_train_ranker` | benchmark, training, importance, ablation, final score | 5.3 GB |
| `07b_ranker_variants` | ensemble and one-ranker variants | 4.5 GB |
| `08_blend_submit` | inference check, test-mode matrices, submission file | 8.3 GB |

Run them with `notebooks/` as the working directory. Notebook outputs are kept so the results can be read without re-running.

## Setup

Tested on Windows with Python 3.12.10.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# PyTorch first, CUDA build (tested with 2.8.0+cu128)
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pytest tests -q
```

Notes learned on Windows:

- LightGBM and XGBoost cannot open paths containing non-ASCII characters (for example an en dash in a folder name). Models are therefore written from Python (`ranker.save` / `ranker.load`); keeping the repo path ASCII-only is still safer.
- `scikit-learn` is required by the LightGBM and XGBoost ranker wrappers.
- A newer PyTorch build was blocked by Windows Application Control on the author's machine; 2.8.0+cu128 works.
- Everything works in chunks (parquet, int32); the largest peak is about 8.4 GB of RAM.

### Getting the data

The data is not in the repository (competition rules). With the Kaggle API (rules accepted, token in the `KAGGLE_API_TOKEN` environment variable):

```powershell
kaggle competitions download -c otto-recommender-system -f sample_submission.csv -p data/raw
kaggle competitions download -c otto-recommender-system -f test.jsonl -p data/raw
kaggle competitions download -c otto-recommender-system -f train.jsonl -p data/raw
```

Then run the notebooks in the order above. Data flow: `data/raw` (jsonl) → `data/interim` (parquet) → `data/processed/split` (train period, validation input and labels) → matrices (`.npz`) and `data/processed/features` → `outputs/models` → `outputs/submissions`.

Submit the file with:

```powershell
kaggle competitions submit -c otto-recommender-system -f outputs/submissions/ranker_single.csv -m "ranker"
```

## Design decisions

| Decision | Reason |
|---|---|
| Two-stage candidate + rerank pipeline, following the 1st place | proven by the top solutions, memory-friendly with sampling |
| Validation follows the official `testset.py` on 7 days | validation input looks like `test.jsonl` (mean events per session 4.25 vs 4.14) and the local gain agreed with the Kaggle gain |
| Hash-based randomness | reproducible sampled mode in chunks, independent random streams |
| NN as a ranker feature, not a pool source | no recall gain at equal budget |
| No popularity fill in the pool | 22% of the slots for under 0.4% of the hits |
| Normalised features | validation uses 3 weeks of history, test uses 4 |
| `eval_dev` / `eval_final` split | decisions and the reported score never use the same sessions |
| LightGBM CPU over XGBoost GPU | faster, same NDCG |

## Limitations and next steps

- Only 20% of the validation sessions train the ranker, and the pool is capped at 200 candidates (candidate Recall@200 is the upper bound of the ranker: 0.6484 in total). More ranker sessions and a larger pool (N = 300 gave a Recall@N of 0.6608 on the same sample) are the cheapest levers still open; both cost RAM and inference time.
- Co-visitation matrices are an approximation (pairs pruned to the top 100 neighbours per item after each parquet part); multi-hop co-visitation and a transformer NN were not tried.
- The test-mode matrices and statistics use 4 weeks of history while the ranker saw 3; the features are normalised for it and the Kaggle gain matches the local gain, but the shift was not measured separately.

## Data and credits

- Dataset: [OTTO session dataset](https://github.com/otto-de/recsys-dataset), CC-BY 4.0 (OTTO GmbH & Co KG). The data is not redistributed here. The header image is the banner of the Kaggle competition page (© OTTO).
- Reference: 1st place solution of the OTTO competition (mrkmakr), plus the public write-ups and code of the 3rd place (TheoViel, Chris Deotte, Giba), `bschifferer/Kaggle-Otto-Comp` and the official `otto-de/recsys-dataset` scripts.
- Author: Wassim, Master WISD (Web Intelligence and Data Science), FSDM, Université Sidi Mohamed Ben Abdellah, Fès. Code released under the MIT License (see [LICENSE](LICENSE)).
