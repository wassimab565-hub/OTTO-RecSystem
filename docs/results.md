# Results

All local scores are weighted Recall@20 (`0.10 * clicks + 0.30 * carts + 0.60 * orders`). Models are always compared on the **same sessions**: absolute scores of different subsets differ (`eval_dev` vs `eval_final` by about 0.009).

## Kaggle late submissions

| Submission | Local | Public | Private |
|---|---|---|---|
| Co-visitation baseline (P3), `baseline_covisitation.csv` | 0.5468 (all validation sessions) | 0.55931 | 0.55884 |
| Candidates + LightGBM rankers (P8), `ranker_single.csv` | 0.5642 (`eval_final`) | 0.57843 | 0.57865 |
| 1st place (reference, not ours) | 0.5884 (own validation set) | – | 0.604 |

Gain over the baseline on the same sessions: +0.0207 local (`eval_final`), +0.0198 Kaggle private.

## Local validation

| Sessions | Model | Clicks | Carts | Orders | Weighted |
|---|---|---|---|---|---|
| all validation sessions (1.78M) | baseline (P3) | 0.5064 | 0.3995 | 0.6272 | 0.5468 |
| `eval_dev` (about 89k) | baseline | 0.5062 | 0.4040 | 0.6355 | 0.5531 |
| `eval_dev` | ranker | 0.5160 | 0.4164 | 0.6617 | 0.5735 |
| `eval_final` (about 89k) | baseline | 0.5041 | 0.3984 | 0.6227 | 0.5435 |
| `eval_final` | **ranker** | **0.5133** | **0.4123** | **0.6486** | **0.5642** |
| 1st place, own validation set (not comparable) | – | 0.5566 | 0.4364 | 0.6696 | 0.5884 |

`eval_final` was read once for the baseline and once for the single ranker; every decision used `eval_dev`.

## Baselines (P3, all validation sessions)

| Baseline | Clicks | Carts | Orders | Weighted |
|---|---|---|---|---|
| popularity, all history | 0.0083 | 0.0085 | 0.0061 | 0.0070 |
| popularity, last 7 days | 0.0075 | 0.0071 | 0.0071 | 0.0071 |
| last interactions | 0.3217 | 0.3081 | 0.5746 | 0.4693 |
| last interactions + popularity | 0.3255 | 0.3106 | 0.5761 | 0.4714 |
| co-visitation + popularity | 0.2560 | 0.1681 | 0.1823 | 0.1854 |
| last + co-visitation + popularity | 0.5064 | 0.3995 | 0.6272 | 0.5468 |

## Candidate Recall@N (P4, 10% sample, 179,100 sessions)

Total recall (weights 0.1 / 0.3 / 0.6, no cap at 20): an upper bound for the ranker, not Recall@20.

| Source | @20 | @50 | @100 | @150 | @200 |
|---|---|---|---|---|---|
| visited | 0.4753 | 0.4797 | 0.4802 | 0.4802 | 0.4802 |
| co-visitation `period` | 0.1816 | 0.2643 | 0.3218 | 0.3581 | 0.3796 |
| co-visitation `type` | 0.1876 | 0.2667 | 0.3227 | 0.3570 | 0.3779 |
| NN alone | 0.3157 | 0.3328 | 0.3467 | 0.3543 | 0.3594 |
| merged pool (with popularity fill) | 0.5405 | 0.5942 | 0.6234 | 0.6381 | 0.6484 |
| merged + NN interleaved | 0.5161 | 0.5740 | 0.6051 | 0.6210 | 0.6317 |
| merged + NN as fill | 0.5405 | 0.5942 | 0.6234 | 0.6381 | 0.6482 |

Final pool (no popularity fill): recall@200 0.6476, 155 candidates per session on average, 200 at most. N = 300 on the same sample: 0.6608.

## Ranker (P6)

| Backend benchmark (`train_orders` sample) | Time | Best iteration | NDCG@20 (internal) |
|---|---|---|---|
| LightGBM CPU | 6 s | 197 | 0.8766 |
| XGBoost GPU | 10 s | 182 | 0.8761 |

Final training (LightGBM CPU): clicks 13 s (best iteration 146, NDCG@20 0.8674), carts 11 s (150, 0.7862), orders 12 s (223, 0.8791). Peak RAM 5.33 GB.

Gain importance by family (share of the total gain):

| Family | Clicks | Carts | Orders |
|---|---|---|---|
| visited | 0.237 | 0.353 | 0.766 |
| session x aid | 0.022 | 0.069 | 0.081 |
| pool | 0.496 | 0.455 | 0.054 |
| covisit type | 0.011 | 0.058 | 0.032 |
| aid | 0.025 | 0.031 | 0.030 |
| session | 0.014 | 0.015 | 0.024 |
| covisit period | 0.184 | 0.012 | 0.007 |
| nn | 0.011 | 0.007 | 0.005 |

Ablation (orders model, `eval_dev`, paired bootstrap 95%; full orders recall 0.6617):

| Removed | Δ orders recall | 95% interval | Δ weighted |
|---|---|---|---|
| `period` features | −0.0001 | [−0.0012, 0.0009] | −0.0001 |
| `type` features | −0.0005 | [−0.0017, 0.0008] | −0.0003 |
| NN cosine | −0.0012 | [−0.0023, −0.0001] | −0.0007 |

## Variants (P7, `eval_dev`)

| Variant | Clicks | Carts | Orders | Weighted |
|---|---|---|---|---|
| single (kept) | 0.5160 | 0.4164 | 0.6617 | 0.5735 |
| ensemble (3 LGBMRankers per type) | 0.5166 | 0.4170 | 0.6618 | 0.5739 |
| one ranker for the three types | 0.5159 | 0.4162 | 0.6603 | 0.5726 |

None beats the single models by more than the noise (about 0.001).

## Inference (P8)

- Check: predictions rebuilt from `val_input` on 5% of `eval_dev` equal the scores of the stored features (0.5292 / 0.4087 / 0.6646 / 0.5743).
- Test mode: matrices rebuilt from the full train (97,523,448 pairs kept); 1,671,803 sessions, 5,015,409 submission rows, 2139 s, peak RAM 8.32 GB.

## Peak memory

| Phase | Peak RAM |
|---|---|
| P1 data preparation | 3.27 GB |
| P2 validation split | 3.24 GB |
| P3 baselines | 5.87 GB |
| P4 matrices | 8.29 GB |
| P4 NN (GPU 3.64 GB) | 8.09 GB |
| P5 features | 8.43 GB |
| P6 rankers | 5.33 GB |
| P7 variants | 4.50 GB |
| P8 test inference | 8.32 GB |
