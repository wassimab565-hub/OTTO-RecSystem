# Experiment log

Chronological record of the experiments and the decisions taken in each phase.

## P1 · Data preparation
- jsonl converted to parquet (int32, chunks of 1M sessions, `ts` in seconds). Train matches the official statistics exactly. `test.jsonl` holds truncated sessions (mean 4.14 events per session vs 8.29 officially).

## P2 · Validation split
- Logic of the official `testset.py` on 7 days, cut at 2022-08-21 21:59:59 UTC. Validation input vs `test.jsonl`: mean events 4.25 vs 4.14, orders 0.98% vs 0.95%.
- All randomness comes from a hash of the session id, so results do not depend on chunking.

## P3 · Baselines
- Best baseline (last + co-visitation + popularity): local 0.5468; Kaggle 0.55931 public / 0.55884 private.
- Co-visitation alone is weak (0.1854); the last interactions carry most of the score.

## P4 · Candidates
- The two weighted co-visitation matrices (`period`, `type`) perform alike (Recall@200 0.3796 vs 0.3779); merged pool 0.6484 at N = 200.
- NN retriever (3 runs): Recall@200 0.2659, 0.3290 (run 2 overfits), 0.3594 (run 3, 5.29M sessions, 15 min, loss 6.07).
- The NN adds no recall to the pool at equal budget (0.6482 as fill, 0.6317 interleaved, vs 0.6484 without), so it is used as a ranker feature (its cosine), not as a pool source.

## P5 · Features and labels
- Popularity fill removed from the pool: it took 22.3% of the slots for 0.14% to 0.37% of the hits (recall@200 0.6484 → 0.6476).
- 32 normalised features per row (validation uses 3 weeks of history, test 4); negatives sampled 5% / 25% / 40%.
- The ranker is trained on validation-week sessions (20%) and evaluated on disjoint sessions (10%, split in `eval_dev` for decisions and `eval_final` for the reported score).

## P6 · Ranker
- Benchmark: LightGBM CPU 6 s / NDCG@20 0.8766 vs XGBoost GPU 10 s / 0.8761. Rule: the faster backend wins unless the other is better by more than 0.001 → **LightGBM CPU**.
- Ranker vs baseline on `eval_final`: 0.5642 vs 0.5435 (+0.0207).
- Ablation (orders, `eval_dev`): without `period` −0.0001, without `type` −0.0005, without NN cosine −0.0012 orders recall. All are below the 0.001 weighted threshold (NN cosine −0.0007 weighted, interval excluding 0). Removing a matrix from the pool would also remove candidates, so both matrices and the NN cosine are kept.

## P7 · Variants (`07b`, `eval_dev`)
- Ensemble +0.0004, one ranker for the three types −0.0009: both within the noise (about 0.001), so the single ranker per type is kept.
- A "ranking gains" variant is identical to the one-ranker variant by construction (labels in a group all share one type) and carries no information.

## P8 · Inference and submission
- Val-mode check passes (identical to four decimals). Full test run 2139 s, peak 8.32 GB.
- Kaggle: 0.57843 public / 0.57865 private (gain +0.0198 private over the baseline, in line with the local +0.0207).

## Open levers (not tried)
- More ranker-train sessions (today 20%), pool N = 300 (candidate Recall@N 0.6608 vs 0.6484), more features, a non-visited-target NN or a transformer, ranking gains with a combined label per (session, item), separate measure of the 3-week vs 4-week history shift.
