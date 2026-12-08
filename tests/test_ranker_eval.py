import numpy as np
import pandas as pd
import pytest

from otto import config
from otto.candidates import baselines
from otto.data import split
from otto.evaluation import metrics, ranker_eval, validation

N_SESSIONS = 6000
POPULAR = np.arange(1000, 1100, dtype=np.int32)


def n_candidates(session):
    return 15 + session % 10  # some sessions have fewer than 20 candidates


def label_aid(session):
    return session % 30


def write_toy(root):
    for name in ("val_input", "val_labels"):
        (root / name).mkdir()
    sessions = np.arange(N_SESSIONS, dtype=np.int32)
    events = {"session": np.repeat(sessions, 2), "aid": np.ones(2 * N_SESSIONS, dtype=np.int32),
              "ts": np.arange(2 * N_SESSIONS, dtype=np.int32), "type": np.zeros(2 * N_SESSIONS, dtype=np.int8)}
    labels = pd.DataFrame({"session": sessions, "type": np.ones(N_SESSIONS, dtype=np.int8),
                           "aid": label_aid(sessions).astype(np.int32)})
    split.write_events(events, root / "val_input", 0)
    split.write_labels(labels, root / "val_labels", 0)
    (root / "features" / "eval").mkdir(parents=True)
    for index, half in enumerate(np.array_split(sessions, 2)):
        rows = [(s, a, (a + s) % n_candidates(s)) for s in half for a in range(n_candidates(s))]
        frame = pd.DataFrame(rows, columns=["session", "aid", "pool_rank"]).astype({"session": "int32", "aid": "int32"})
        frame["pool_rank"] = frame["pool_rank"].astype("float32")
        frame["y_carts"] = 0
        frame.to_parquet(root / "features" / "eval" / f"part_{index:04d}.parquet", index=False)


def pool_predict(chunk):
    sessions = np.unique(chunk["session"])
    rows = []
    for s in sessions:
        aids = np.arange(n_candidates(s))
        rows.append(pd.DataFrame({"session": np.int32(s), "aid": aids[np.argsort((aids + s) % len(aids))][:20]}))
    padded = baselines.fill([pd.concat(rows), baselines.popularity_frame(sessions, POPULAR)], k=20)
    return baselines.to_predictions([padded] * 3)


@pytest.fixture
def toy(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SPLIT_DIR", tmp_path)
    monkeypatch.setattr(config, "FEATURES_DIR", tmp_path / "features")
    write_toy(tmp_path)


def test_top_k_is_deterministic_with_ties_and_best_first():
    out = ranker_eval.top_k(np.array([1, 1, 1, 1, 2]), np.array([9, 3, 5, 4, 7]), np.array([0.5, 0.5, 0.9, 0.1, 0.2]), k=3)
    assert out[out["session"] == 1]["aid"].tolist() == [5, 3, 9] and out[out["session"] == 2]["aid"].tolist() == [7]


def test_padding_fills_short_sessions_without_duplicates():
    top = pd.DataFrame({"session": [1, 1, 2], "aid": [1000, 5, 6]}).astype("int32")
    out = ranker_eval.pad_with_popular(top, POPULAR, k=4)
    assert out[out["session"] == 1]["aid"].tolist() == [1000, 5, 1001, 1002]
    assert out[out["session"] == 2]["aid"].tolist() == [6, 1000, 1001, 1002]


@pytest.mark.parametrize("role", ["eval_dev", "eval_final", "eval"])
def test_features_scoring_equals_validation_score(toy, role):
    expected = validation.score(pool_predict, role=role)
    got = ranker_eval.score(ranker_eval.pool_scorer, POPULAR, role)
    assert expected["carts"] > 0 and got == pytest.approx(expected)


def test_scale_and_roles_cover_the_right_sessions(toy):
    for scale in (1.0, 0.5):
        expected = validation.score(pool_predict, role="eval_dev", scale=scale)
        assert ranker_eval.score(ranker_eval.pool_scorer, POPULAR, "eval_dev", scale) == pytest.approx(expected)
    dev = ranker_eval.session_counts(ranker_eval.pool_scorer, POPULAR, "eval_dev", "carts")
    final = ranker_eval.session_counts(ranker_eval.pool_scorer, POPULAR, "eval_final", "carts")
    assert not set(dev.index) & set(final.index)


def test_session_counts_sum_to_the_score_and_bootstrap_is_paired(toy):
    counts = ranker_eval.session_counts(ranker_eval.pool_scorer, POPULAR, "eval_dev", "carts")
    assert ranker_eval.recall(counts) == pytest.approx(ranker_eval.score(ranker_eval.pool_scorer, POPULAR, "eval_dev")["carts"])
    worse = counts.assign(hits=(counts["hits"] * 0).astype(int))
    diff = ranker_eval.bootstrap_diff(counts, worse, n_boot=50)
    assert diff["delta"] == pytest.approx(-ranker_eval.recall(counts)) and diff["high"] <= 0
    assert ranker_eval.bootstrap_diff(counts, counts, n_boot=20)["delta"] == 0
    with pytest.raises(ValueError):
        ranker_eval.bootstrap_diff(counts, counts.iloc[1:])


def test_model_scorer_runs_end_to_end(toy):
    from otto.models import ranker, ranker_data

    rng = np.random.default_rng(0)
    session = np.repeat(np.arange(800, dtype=np.int32), 10)
    rank = np.tile(np.arange(10, dtype=np.float32), 800)
    train = pd.DataFrame({"session": session, "aid": np.tile(np.arange(10, dtype=np.int32), 800), "pool_rank": rank,
                          "label": (rng.random(len(rank)) < 0.3 - 0.025 * rank).astype(np.int8)})
    model = ranker.fit_lgbm(ranker_data.make_sets(train), {"n_estimators": 20})
    scores = ranker_eval.score(ranker_eval.model_scorer({k: model for k in ranker_eval.KINDS}), POPULAR, "eval_dev")
    assert set(scores) == {"clicks", "carts", "orders", "total"} and scores["carts"] > 0
