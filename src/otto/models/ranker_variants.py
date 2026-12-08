import numpy as np
import pandas as pd

from otto.evaluation import metrics, ranker_eval
from otto.models import ranker, ranker_data

KINDS = tuple(metrics.TYPE_IDS)
ENSEMBLE_PARAMS = [  # experimental: different capacity and seeds; scores are averaged (as the 1st place)
    {},
    dict(num_leaves=127, min_child_samples=50, colsample_bytree=0.7, random_state=1),
    dict(num_leaves=31, min_child_samples=200, colsample_bytree=0.9, learning_rate=0.08, random_state=2),
]
GAINS = {"clicks": 1, "carts": 3, "orders": 6}  # ranking gains of the 5th place writeup (experimental)
GAIN_PARAMS = {"label_gain": list(range(max(GAINS.values()) + 1))}  # gain = label
VARIANTS = ("single", "ensemble", "stacked", "stacked_gain")


def fit_ensemble(sets, params_list=ENSEMBLE_PARAMS, fit=ranker.fit_lgbm):
    return [fit(sets, params) for params in params_list]


def ensemble_scorer(models):
    """models: type -> list of models; the score is the mean of the raw scores."""
    return lambda frame, kind: np.mean([ranker.predict(model, frame) for model in models[kind]], axis=0)


def save_ensemble(models, kind):
    for index, model in enumerate(models):
        ranker.save(model, f"{kind}_{index}")


def load_ensemble(kind, size=len(ENSEMBLE_PARAMS), backend="lgbm"):
    return [ranker.load(f"{kind}_{index}", backend) for index in range(size)]


def stack_tables(frames, gains=None):
    """One table for all types: column target_type (0 clicks, 1 carts, 2 orders); label scaled by the gain if given."""
    parts = []
    for kind in KINDS:
        part = frames[kind].copy()
        part["target_type"] = np.float32(metrics.TYPE_IDS[kind])
        if gains:
            part["label"] = (part["label"] * gains[kind]).astype(np.int8)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def stacked_sets(stacked, drop_prefixes=()):
    """Fit / internal sets of the stacked table; group = (session, type), split by the original session."""
    columns = ranker_data.feature_columns(stacked, drop_prefixes)
    original = stacked["session"].to_numpy()
    fit, internal = ranker_data.train_mask(original), ranker_data.internal_mask(original)
    stacked["session"] = (original.astype(np.int64) * len(KINDS) + stacked["target_type"].to_numpy()).astype(np.int32)
    return {"columns": columns, "train": ranker_data.subset(stacked, fit, columns),
            "val": ranker_data.subset(stacked, internal, columns)}


def stacked_scorer(model):
    return lambda frame, kind: ranker.predict(model, frame.assign(target_type=np.float32(metrics.TYPE_IDS[kind])))


def load_scorer(variant, backend="lgbm"):
    """Scorer of a trained variant, from the saved models."""
    if variant == "single":
        return ranker_eval.model_scorer({kind: ranker.load(kind, backend) for kind in KINDS})
    if variant == "ensemble":
        return ensemble_scorer({kind: load_ensemble(kind, backend=backend) for kind in KINDS})
    if variant in ("stacked", "stacked_gain"):
        return stacked_scorer(ranker.load(variant, backend))
    raise ValueError(f"variant must be one of {VARIANTS}")
