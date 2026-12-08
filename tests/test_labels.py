import numpy as np
import pandas as pd

from otto import config
from otto.data import split
from otto.features import aid, dataset, labels


def table(rows, columns):
    return pd.DataFrame(rows, columns=columns).astype({c: "int32" for c in columns})


def pool_of(rows):
    return table(rows, ["session", "aid"])


LABELS = table([(1, 0, 5), (1, 1, 6), (1, 1, 7), (2, 2, 6)], ["session", "type", "aid"])


def test_add_labels_per_type_and_session():
    out = labels.add_labels(pool_of([(1, 5), (1, 6), (1, 9), (2, 6), (2, 5), (3, 5)]), LABELS)
    assert out["y_clicks"].tolist() == [1, 0, 0, 0, 0, 0]
    assert out["y_carts"].tolist() == [0, 1, 0, 0, 0, 0]
    assert out["y_orders"].tolist() == [0, 0, 0, 1, 0, 0]
    assert out["has_clicks"].tolist() == [True, True, True, False, False, False]
    assert out["has_orders"].tolist() == [False, False, False, True, True, False]


def labelled(n_sessions=3000, per_session=40):
    session = np.repeat(np.arange(n_sessions, dtype=np.int32), per_session)
    frame = pd.DataFrame({"session": session, "aid": np.tile(np.arange(per_session, dtype=np.int32), n_sessions)})
    rng = np.random.default_rng(0)
    for kind in labels.KINDS:
        has = rng.random(n_sessions) < 0.5
        frame[f"has_{kind}"] = has[session]
        frame[f"y_{kind}"] = (frame[f"has_{kind}"] & (frame["aid"] < 2)).astype(np.int8)
    return frame


def test_training_rows_keep_positives_skip_sessions_without_label_and_sample_negatives():
    frame = labelled()
    for kind, rate in labels.NEGATIVE_RATES.items():
        rows = labels.training_rows(frame, kind, rate)
        eligible = frame[f"has_{kind}"].to_numpy()
        positive = frame[f"y_{kind}"].to_numpy() == 1
        assert rows[positive].all() and not rows[~eligible].any()
        assert abs(rows[eligible & ~positive].mean() - rate) < 0.01
    assert labels.training_rows(frame, "carts", 0.0).sum() == (frame["y_carts"] == 1).sum()
    assert labels.training_rows(frame, "carts", 1.0).sum() == frame["has_carts"].sum()


def test_sampling_is_deterministic_and_independent_of_chunking():
    frame = labelled()
    whole = labels.training_rows(frame, "orders", 0.4)
    assert (whole == labels.training_rows(frame, "orders", 0.4)).all()
    halves = [labels.training_rows(part.reset_index(drop=True), "orders", 0.4)
              for part in (frame.iloc[:60_000], frame.iloc[60_000:])]
    assert (np.concatenate(halves) == whole).all()
    assert not (labels.training_rows(frame, "clicks", 0.25) == labels.training_rows(frame, "carts", 0.25)).all()


def toy_features(n=20):
    frame = labelled(n, 10)
    frame["f1"] = np.arange(len(frame), dtype=np.float32)
    return frame


def test_write_part_eval_keeps_every_row_and_train_one_file_per_type(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FEATURES_DIR", tmp_path)
    frame = toy_features()
    stats = dataset.write_part(frame, "eval", 0)
    saved = pd.read_parquet(tmp_path / "eval" / "part_0000.parquet")
    assert len(saved) == len(frame) == stats["eval"]["rows"]
    assert set(labels.Y_COLUMNS) <= set(saved) and not set(labels.HAS_COLUMNS) & set(saved)
    stats = dataset.write_part(frame, "train", 0, rates={"clicks": 1.0, "carts": 0.0, "orders": 0.5})
    clicks = pd.read_parquet(tmp_path / "train_clicks" / "part_0000.parquet")
    carts = pd.read_parquet(tmp_path / "train_carts" / "part_0000.parquet")
    assert len(clicks) == frame["has_clicks"].sum() and clicks["label"].sum() == frame["y_clicks"].sum()
    assert len(carts) == carts["label"].sum() == stats["train_carts"]["rows"] and "y_carts" not in carts


def test_build_chunk_labels_follow_the_pool_rows():
    events = {"session": np.array([1, 1, 2], dtype=np.int32), "aid": np.array([5, 6, 5], dtype=np.int32),
              "ts": np.array([0, 60, 0], dtype=np.int32), "type": np.zeros(3, dtype=np.int8)}
    pool = pool_of([(2, 5), (1, 6), (1, 7)]).assign(pool_rank=[0, 0, 1])
    chunk_labels = table([(1, 1, 7), (2, 0, 5)], ["session", "type", "aid"])
    chunk_labels["type"] = chunk_labels["type"].astype("int8")
    small = aid.aid_table(aid.aid_counts([events], 1000), n_aids=10)
    out = dataset.build_chunk(events, chunk_labels, lambda e: pool, small, lambda e, p: np.zeros(len(p)))
    assert out[["session", "aid"]].values.tolist() == [[2, 5], [1, 6], [1, 7]]
    assert out["y_carts"].tolist() == [0, 0, 1] and out["y_clicks"].tolist() == [1, 0, 0]
    assert out["has_carts"].tolist() == [False, True, True]


def write_toy_split(root, n=2000):
    for name in ("val_input", "val_labels"):
        (root / name).mkdir()
    events = {"session": np.repeat(np.arange(n, dtype=np.int32), 2), "aid": np.ones(2 * n, dtype=np.int32),
              "ts": np.arange(2 * n, dtype=np.int32), "type": np.zeros(2 * n, dtype=np.int8)}
    toy = pd.DataFrame({"session": np.arange(n, dtype=np.int32), "type": np.zeros(n, dtype=np.int8),
                        "aid": np.ones(n, dtype=np.int32)})
    split.write_events(events, root / "val_input", 0)
    split.write_labels(toy, root / "val_labels", 0)


def test_iter_chunks_cover_the_role_sessions_once_with_their_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SPLIT_DIR", tmp_path)
    write_toy_split(tmp_path)
    everyone = np.arange(2000, dtype=np.int32)
    for role in ("train", "eval"):
        chunks = list(dataset.iter_chunks(role, 1.0, 50))
        seen = np.concatenate([np.unique(events["session"]) for events, _ in chunks])
        assert (np.sort(seen) == everyone[split.ranker_mask(everyone, role)]).all()
        assert all(len(np.unique(events["session"])) <= 50 for events, _ in chunks)
        assert all(set(lab["session"]) == set(events["session"]) for events, lab in chunks)


def test_build_refuses_to_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "FEATURES_DIR", tmp_path)
    (tmp_path / "eval").mkdir()
    try:
        dataset.build("eval", 1.0, None, None, None)
    except FileExistsError:
        return
    raise AssertionError("existing output must not be overwritten")
