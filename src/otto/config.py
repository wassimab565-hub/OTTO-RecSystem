# src/otto/
from pathlib import Path

MODE = "val"  # "val" for local validation, "test" for the final test run

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
SPLIT_DIR = PROCESSED_DIR / "split"
FEATURES_DIR = PROCESSED_DIR / "features"

DOCS_DIR = ROOT / "docs"
FIGURES_DIR = DOCS_DIR / "figures"

OUTPUTS_DIR = ROOT / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"
SUBMISSIONS_DIR = OUTPUTS_DIR / "submissions"

SEED = 42
VAL_DAYS = 7  # length of the validation week (official testset.py --days)

# Validation sessions used by the ranker (P5): disjoint shares chosen by an independent hash.
# Other salts in use: SEED (validation cut), SEED + 1 (sampling), SEED + 100 (NN training cut),
# SEED + 300 (negative sampling), SEED + 400 (ranker internal validation).
RANKER_SALT = SEED + 200
RANKER_TRAIN_SHARE = 0.2
RANKER_EVAL_SHARE = 0.1  # split in two equal halves: eval_dev (decisions) and eval_final (final score)

# P6: internal validation of the ranker (early stopping), taken inside the ranker-train sessions.
RANKER_INTERNAL_SALT = SEED + 400
RANKER_INTERNAL_SHARE = 0.1

assert MODE in ("val", "test"), "MODE must be 'val' or 'test'"
assert RANKER_TRAIN_SHARE + RANKER_EVAL_SHARE <= 1