import warnings

import numpy as np
import pandas as pd

from otto import config

EARLY_STOP = 50
EVAL_AT = 20
LGBM_PARAMS = dict(objective="lambdarank", learning_rate=0.05, num_leaves=63, min_child_samples=100,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_estimators=1000,
                   random_state=config.SEED, verbose=-1)
XGB_PARAMS = dict(objective="rank:ndcg", learning_rate=0.05, max_depth=7, subsample=0.8, colsample_bytree=0.8,
                  n_estimators=1000, tree_method="hist", device="cuda", eval_metric=f"ndcg@{EVAL_AT}",
                  early_stopping_rounds=EARLY_STOP, random_state=config.SEED)


def fit_lgbm(sets, params=None):
    """LGBMRanker (lambdarank, group = session) with early stopping on the internal set; returns the booster."""
    import lightgbm as lgb

    model = lgb.LGBMRanker(**{**LGBM_PARAMS, **(params or {})})
    train, val = sets["train"], sets["val"]
    with warnings.catch_warnings():  # LightGBM 4.7 deprecates eval_set; older versions need it
        warnings.filterwarnings("ignore", message=".*eval_set.*")
        model.fit(train["X"], train["y"], group=train["sizes"], eval_set=[(val["X"], val["y"])],
                  eval_group=[val["sizes"]], eval_at=[EVAL_AT],
                  callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False), lgb.log_evaluation(100)])
    return model.booster_


def fit_xgb(sets, params=None):
    """XGBRanker (rank:ndcg, qid = session) with early stopping on the internal set; returns the booster."""
    import xgboost as xgb

    model = xgb.XGBRanker(**{**XGB_PARAMS, **(params or {})})
    train, val = sets["train"], sets["val"]
    model.fit(train["X"], train["y"], qid=train["session"], eval_set=[(val["X"], val["y"])],
              eval_qid=[val["session"]], verbose=False)
    return model.get_booster()


def is_lgbm(model):
    return hasattr(model, "feature_importance")


def feature_names(model):
    return list(model.feature_name() if is_lgbm(model) else model.feature_names)


def predict(model, frame):
    """Scores of the rows of `frame` (columns picked by the model's feature names)."""
    features = frame[feature_names(model)]
    if is_lgbm(model):
        return model.predict(features).astype(np.float32)
    import xgboost as xgb

    best = getattr(model, "best_iteration", None)
    rounds = (0, best + 1) if best is not None else (0, 0)
    return model.predict(xgb.DMatrix(features), iteration_range=rounds).astype(np.float32)


def importance(model):
    """Share of the total gain of each feature, largest first."""
    if is_lgbm(model):
        gain = pd.Series(model.feature_importance("gain"), index=model.feature_name(), dtype=float)
    else:
        score = model.get_score(importance_type="total_gain")
        gain = pd.Series({name: score.get(name, 0.0) for name in model.feature_names}, dtype=float)
    return (gain / max(gain.sum(), 1e-12)).sort_values(ascending=False)


def model_path(kind, backend):
    return config.MODELS_DIR / f"ranker_{kind}.{'txt' if backend == 'lgbm' else 'json'}"


def save(model, kind):
    path = model_path(kind, "lgbm" if is_lgbm(model) else "xgb")
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(path))
    return path


def load(kind, backend):
    path = model_path(kind, backend)
    if backend == "lgbm":
        import lightgbm as lgb

        return lgb.Booster(model_file=str(path))
    import xgboost as xgb

    model = xgb.Booster()
    model.load_model(str(path))
    return model


def ndcg_at_k(session, label, score, k=EVAL_AT):
    """Mean NDCG@k over the sessions that have a positive (same definition for every backend)."""
    frame = pd.DataFrame({"session": session, "label": label, "score": score})
    frame = frame.sort_values(["session", "score"], ascending=[True, False], kind="stable")
    rank = frame.groupby("session", sort=False).cumcount().to_numpy()
    discount = 1.0 / np.log2(rank + 2)
    dcg = pd.Series(np.where(rank < k, frame["label"].to_numpy() * discount, 0.0)).groupby(
        frame["session"].to_numpy()).sum()
    n_pos = frame.groupby("session")["label"].sum()
    ideal = np.concatenate(([0.0], np.cumsum(1.0 / np.log2(np.arange(k) + 2))))
    idcg = pd.Series(ideal[np.minimum(n_pos.to_numpy(), k).astype(int)], index=n_pos.index)
    has_positive = n_pos > 0
    return float((dcg[has_positive] / idcg[has_positive]).mean())
