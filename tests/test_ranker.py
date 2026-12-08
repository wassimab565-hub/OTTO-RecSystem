import numpy as np
import pandas as pd
import pytest

from otto import config
from otto.models import ranker, ranker_data

lgb = pytest.importorskip("lightgbm")


def toy(n_sessions=1500, per_session=8, seed=0):
    rng = np.random.default_rng(seed)
    session = np.repeat(np.arange(n_sessions, dtype=np.int32), per_session)
    signal = rng.random(len(session)).astype(np.float32)
    noise = rng.random(len(session)).astype(np.float32)
    label = (signal + 0.1 * rng.random(len(session)) > 0.85).astype(np.int8)
    return pd.DataFrame({"session": session, "aid": np.tile(np.arange(per_session, dtype=np.int32), n_sessions),
                         "signal": signal, "noise": noise, "label": label})


def test_lgbm_learns_the_signal_and_roundtrips_through_disk(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    data = toy()
    sets = ranker_data.make_sets(data)
    model = ranker.fit_lgbm(sets, {"n_estimators": 60})
    scores = ranker.predict(model, data)
    assert ranker.ndcg_at_k(data["session"], data["label"], scores) > 0.9
    assert ranker.importance(model).idxmax() == "signal"
    path = ranker.save(model, "orders")
    assert path.name == "ranker_orders.txt"
    assert np.allclose(ranker.predict(ranker.load("orders", "lgbm"), data), scores, atol=1e-6)


def test_xgb_cpu_learns_the_signal_and_roundtrips_through_disk(tmp_path, monkeypatch):
    pytest.importorskip("xgboost")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    data = toy()
    model = ranker.fit_xgb(ranker_data.make_sets(data), {"device": "cpu", "n_estimators": 60})
    scores = ranker.predict(model, data)
    assert ranker.ndcg_at_k(data["session"], data["label"], scores) > 0.9
    assert ranker.importance(model).idxmax() == "signal"
    ranker.save(model, "carts")
    assert np.allclose(ranker.predict(ranker.load("carts", "xgb"), data), scores, atol=1e-5)


def test_ndcg_known_values():
    session = np.array([1, 1, 1, 2, 2, 3, 3])
    label = np.array([0, 1, 0, 1, 0, 0, 0])
    score = np.array([0.9, 0.5, 0.1, 0.9, 0.1, 0.5, 0.4])
    # session 1: positive at rank 2 -> 1/log2(3); session 2: rank 1 -> 1; session 3: no positive, ignored
    assert ranker.ndcg_at_k(session, label, score) == pytest.approx((1 / np.log2(3) + 1) / 2)
