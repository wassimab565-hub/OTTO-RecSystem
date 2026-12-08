import numpy as np
import pandas as pd
import pytest

from otto.models import ranker_data


def frame(n_sessions=4000, per_session=5):
    session = np.repeat(np.arange(n_sessions, dtype=np.int32), per_session)
    rng = np.random.default_rng(0)
    return pd.DataFrame({"session": session, "aid": np.tile(np.arange(per_session, dtype=np.int32), n_sessions),
                         "pool_rank": np.tile(np.arange(per_session, dtype=np.float32), n_sessions),
                         "period_rank": rng.random(len(session)).astype(np.float32),
                         "type_score_ratio": rng.random(len(session)).astype(np.float32),
                         "nn_cosine": rng.random(len(session)).astype(np.float32),
                         "s_last_type": np.zeros(len(session), dtype=np.float32),
                         "label": (rng.random(len(session)) < 0.1).astype(np.int8)})


def test_group_sizes_and_contiguity_check():
    assert ranker_data.group_sizes(np.array([1, 1, 2, 2, 2, 5], dtype=np.int32)).tolist() == [2, 3, 1]
    with pytest.raises(ValueError):
        ranker_data.group_sizes(np.array([1, 2, 1], dtype=np.int32))


def test_feature_columns_and_ablation_groups():
    data = frame()
    data["y_carts"], data["has_carts"] = 0, True
    assert ranker_data.feature_columns(data) == ["pool_rank", "period_rank", "type_score_ratio", "nn_cosine", "s_last_type"]
    kept = ranker_data.feature_columns(data, ranker_data.GROUPS["type"])
    assert "type_score_ratio" in ranker_data.feature_columns(data) and "type_score_ratio" not in kept
    assert "s_last_type" in kept  # only the prefix 'type_' is dropped
    assert "nn_cosine" not in ranker_data.feature_columns(data, ranker_data.GROUPS["nn"])


def test_internal_and_fit_sets_are_disjoint_by_session_and_deterministic():
    sets = ranker_data.make_sets(frame())
    train, val = set(sets["train"]["session"]), set(sets["val"]["session"])
    assert train and val and not train & val
    assert abs(len(val) / 4000 - 0.1) < 0.02
    assert sets["train"]["sizes"].sum() == len(sets["train"]["y"])
    again = ranker_data.make_sets(frame())
    assert (again["val"]["session"] == sets["val"]["session"]).all()


def test_benchmark_fraction_stays_outside_the_internal_set():
    sets = ranker_data.make_sets(frame(), fraction=0.3)
    assert not set(sets["train"]["session"]) & set(sets["val"]["session"])
    assert 0.2 < len(set(sets["train"]["session"])) / 4000 < 0.4


def test_family_names():
    assert [ranker_data.family(c) for c in ("nn_cosine", "sa_carts", "a_pct_all", "s_len", "pool_rank", "period_rank",
                                            "type_rank", "visited_rank", "s_last_type")] == [
        "nn", "session x aid", "aid", "session", "pool", "covisit period", "covisit type", "visited", "session"]
