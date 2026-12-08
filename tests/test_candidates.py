import numpy as np
import pandas as pd

from otto.candidates import baselines, covisitation
from otto.evaluation import validation


def events(rows):
    session, aid, ts, kind = (np.array(col) for col in zip(*rows))
    return {"session": session.astype(np.int32), "aid": aid.astype(np.int32),
            "ts": ts.astype(np.int32), "type": kind.astype(np.int8)}


def ranked(frame, session):
    return frame[frame["session"] == session]["aid"].tolist()


def test_last_aids_most_recent_first_and_distinct():
    ev = events([(1, 5, 10, 0), (1, 6, 11, 0), (1, 5, 12, 0), (1, 7, 13, 0), (2, 9, 10, 0)])
    last = baselines.last_aids(ev)
    assert ranked(last, 1) == [7, 5, 6]
    assert ranked(last, 2) == [9]
    assert ranked(baselines.last_aids(ev, k=2), 1) == [7, 5]


def test_fill_keeps_priority_order_and_removes_duplicates():
    first = pd.DataFrame({"session": [1, 1, 2], "aid": [3, 4, 8]})
    second = pd.DataFrame({"session": [1, 1, 1, 2, 2], "aid": [4, 5, 6, 8, 9]})
    out = baselines.fill([first, second], k=3)
    assert ranked(out, 1) == [3, 4, 5]
    assert ranked(out, 2) == [8, 9]


def test_popularity_counts_and_top_aids():
    ev = events([(1, 2, 100, 0), (1, 2, 200, 0), (1, 3, 200, 0), (2, 3, 900, 1), (2, 3, 950, 1)])
    counts = baselines.popularity_counts([ev], end_ts=86400 + 500, recent_days=1)
    assert counts["all"][0].tolist() == [0, 0, 2, 1]
    assert counts["all"][1].tolist() == [0, 0, 0, 2]
    assert counts["recent"][0].sum() == 0 and counts["recent"][1].tolist() == [0, 0, 0, 2]
    top = baselines.top_aids(counts["all"], k=2)
    assert top[0].tolist() == [2, 3] and top[1][0] == 3


def test_predictions_have_one_block_per_type_and_20_distinct_aids():
    ev = events([(1, 5, 10, 0), (1, 6, 11, 0), (2, 7, 10, 0), (2, 5, 11, 1)])
    top = [np.arange(100, 120, dtype=np.int32)] * 3
    pred = baselines.predict_last(ev, top)
    counts = pred.groupby(["session", "type"]).size()
    assert (counts == 20).all() and len(counts) == 6
    assert not pred.duplicated(["session", "type", "aid"]).any()
    assert baselines.predict_popularity(ev, top).groupby(["session", "type"]).size().eq(20).all()


def test_pair_keys_respect_window_gap_and_self_pairs():
    ev = events([(1, 1, 0, 0), (1, 2, 10, 0), (1, 2, 20, 0), (1, 3, 100000, 0), (2, 4, 0, 0)])
    keys = covisitation.pair_keys(ev, window=4, max_gap=3600)
    pairs = {(int(k >> covisitation.KEY_BITS), int(k & covisitation.KEY_MASK)) for k in keys}
    assert pairs == {(1, 2), (2, 1)}


def test_matrix_counts_and_neighbours():
    ev = events([(1, 1, 0, 0), (1, 2, 10, 0), (2, 1, 0, 0), (2, 2, 5, 0), (3, 1, 0, 0), (3, 3, 5, 0)])
    matrix = covisitation.build([ev], n_chunks=2, top_k=3)
    assert matrix["neighbors"][1].tolist()[:2] == [2, 3]
    assert matrix["weights"][1].tolist()[:2] == [2, 1]
    assert matrix["neighbors"][2].tolist()[0] == 1 and matrix["neighbors"][0].tolist() == [-1, -1, -1]


def test_matrix_uses_only_the_given_history():
    history = events([(1, 1, 0, 0), (1, 2, 10, 0)])
    later = events([(2, 1, 5000, 0), (2, 9, 5010, 0)])
    matrix = covisitation.build([history], top_k=3)
    assert 9 not in matrix["neighbors"] and len(matrix["neighbors"]) == 3
    both = covisitation.build([history, later], top_k=3)
    assert 9 in both["neighbors"]


def test_predictions_do_not_depend_on_other_sessions_in_the_chunk():
    history = events([(s, a, 10 * i, 0) for s in range(20) for i, a in enumerate([1, 2, 3, 4])])
    matrix = covisitation.build([history], top_k=5)
    top = [np.arange(100, 120, dtype=np.int32)] * 3
    alone = events([(7, 1, 0, 0), (7, 2, 5, 0)])
    other = events([(8, 3, 0, 0), (8, 4, 5, 0)])
    mixed = {col: np.concatenate([alone[col], other[col]]) for col in alone}
    p_alone = covisitation.predict(alone, matrix, top)
    p_mixed = covisitation.predict(mixed, matrix, top)
    p_mixed = p_mixed[p_mixed["session"] == 7]
    assert p_alone.sort_values(["type"], kind="stable")["aid"].tolist() == \
        p_mixed.sort_values(["type"], kind="stable")["aid"].tolist()


def test_iter_chunks_cover_all_sessions_without_splitting_one():
    ev = events([(s, 1, i, 0) for s in range(7) for i in range(1 + s % 3)])
    chunks = list(validation.iter_chunks(ev, 3))
    assert [len(np.unique(c["session"])) for c in chunks] == [3, 3, 1]
    assert sum(len(c["session"]) for c in chunks) == len(ev["session"])
    assert not set(chunks[0]["session"]) & set(chunks[1]["session"])
