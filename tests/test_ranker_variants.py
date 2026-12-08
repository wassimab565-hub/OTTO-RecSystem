import numpy as np
import pandas as pd
import pytest

from otto import config
from otto.models import ranker, ranker_data, ranker_variants

pytest.importorskip("lightgbm")


def table(seed, n_sessions=1500, per_session=6):
    rng = np.random.default_rng(seed)
    session = np.repeat(np.arange(n_sessions, dtype=np.int32), per_session)
    signal = rng.random(len(session)).astype(np.float32)
    return pd.DataFrame({"session": session, "aid": np.tile(np.arange(per_session, dtype=np.int32), n_sessions),
                         "signal": signal, "label": (signal > 0.8).astype(np.int8)})


def frames():
    return {kind: table(seed) for seed, kind in enumerate(ranker_variants.KINDS)}


def test_stack_tables_adds_the_type_and_scales_labels_by_gain():
    stacked = ranker_variants.stack_tables(frames(), ranker_variants.GAINS)
    assert len(stacked) == 3 * len(table(0))
    assert sorted(stacked["target_type"].unique().tolist()) == [0.0, 1.0, 2.0]
    for type_id, kind in enumerate(ranker_variants.KINDS):
        assert stacked.loc[stacked["target_type"] == type_id, "label"].max() == ranker_variants.GAINS[kind]
    assert "target_type" in ranker_data.feature_columns(stacked)


def test_stacked_groups_are_per_session_and_type_and_split_by_original_session():
    sets = ranker_variants.stacked_sets(ranker_variants.stack_tables(frames()))
    train, val = sets["train"], sets["val"]
    assert train["sizes"].sum() == len(train["y"]) and set(train["sizes"]) == {6}
    original = lambda part: set(part["session"] // 3)
    assert original(train) and original(val) and not original(train) & original(val)


def test_stacked_model_with_gains_and_scorer(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    stacked = ranker_variants.stack_tables(frames(), ranker_variants.GAINS)
    model = ranker.fit_lgbm(ranker_variants.stacked_sets(stacked), {**ranker_variants.GAIN_PARAMS, "n_estimators": 30})
    ranker.save(model, "stacked_gain")
    scorer = ranker_variants.load_scorer("stacked_gain")
    frame = table(9)
    scores = scorer(frame, "orders")
    assert len(scores) == len(frame) and np.corrcoef(scores, frame["signal"])[0, 1] > 0.5
    assert "target_type" in ranker.feature_names(ranker.load("stacked_gain", "lgbm"))  # the scorer supplies it


def test_ensemble_scorer_is_the_mean_and_roundtrips(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
    data = table(3)
    sets = ranker_data.make_sets(data)
    models = ranker_variants.fit_ensemble(sets, [{"n_estimators": 20}, {"n_estimators": 30, "num_leaves": 15}])
    ranker_variants.save_ensemble(models, "orders")
    loaded = ranker_variants.load_ensemble("orders", 2)
    scorer = ranker_variants.ensemble_scorer({"orders": loaded})
    expected = np.mean([ranker.predict(model, data) for model in models], axis=0)
    assert np.allclose(scorer(data, "orders"), expected, atol=1e-6)


def test_unknown_variant_is_rejected():
    with pytest.raises(ValueError):
        ranker_variants.load_scorer("blend")
