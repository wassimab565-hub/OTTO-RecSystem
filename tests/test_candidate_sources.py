import numpy as np
import pandas as pd

from otto.candidates import baselines, covisit_weighted, pool, visited

END_TS = 10_000


def events(rows):
    session, aid, ts, kind = (np.array(col) for col in zip(*rows))
    return {"session": session.astype(np.int32), "aid": aid.astype(np.int32),
            "ts": ts.astype(np.int32), "type": kind.astype(np.int8)}


def ranked(frame, session):
    return frame[frame["session"] == session]["aid"].tolist()


def history():
    return events([(s, a, 10 * i, 0) for s in range(20) for i, a in enumerate([1, 2, 3, 4])])


def test_visited_ranks_recent_and_bought_aids_first_and_has_no_duplicates():
    ev = events([(1, 5, 10, 0), (1, 6, 11, 1), (1, 5, 12, 0), (1, 7, 13, 0), (2, 9, 10, 0)])
    out = visited.candidates(ev, n=10)
    assert ranked(out, 1) == [6, 7, 5] and ranked(out, 2) == [9]
    assert not out.duplicated(["session", "aid"]).any()
    assert ranked(visited.candidates(ev, n=2), 1) == [6, 7]


def test_visited_only_returns_aids_of_the_input():
    ev = events([(1, 5, 10, 0), (1, 6, 11, 0), (2, 7, 10, 0)])
    out = visited.candidates(ev, n=10)
    assert set(out["aid"]) == {5, 6, 7} and set(ranked(out, 2)) == {7}


def test_pair_weights_by_type_and_by_period():
    ev = events([(1, 1, 0, 0), (1, 2, 10, 1)])
    keys, w = covisit_weighted.pair_weights(ev, END_TS, "type", window=3)
    by_pair = {(int(k >> covisit_weighted.KEY_BITS), int(k & covisit_weighted.KEY_MASK)): float(v)
               for k, v in zip(keys, w)}
    assert by_pair == {(1, 2): 6.0, (2, 1): 1.0}
    end = 30 * 86400
    old = events([(1, 1, 0, 0), (1, 2, 10, 0)])
    recent = events([(1, 1, end - 20, 0), (1, 2, end - 10, 0)])
    w_old = covisit_weighted.pair_weights(old, end, "period", window=3)[1]
    w_recent = covisit_weighted.pair_weights(recent, end, "period", window=3)[1]
    assert w_old[0] == 1.0 and w_recent[0] > 3.9


def test_matrix_sums_weights_and_keeps_top_k():
    ev = events([(1, 1, 0, 0), (1, 2, 10, 1), (2, 1, 0, 0), (2, 2, 5, 1), (3, 1, 0, 0), (3, 3, 5, 0)])
    matrix = covisit_weighted.build([ev], END_TS, "type", top_k=2, n_chunks=2)
    assert matrix["neighbors"][1].tolist() == [2, 3] and matrix["weights"][1].tolist() == [12.0, 1.0]
    assert matrix["neighbors"][0].tolist() == [-1, -1]


def test_candidates_have_no_duplicates_and_respect_n():
    matrix = covisit_weighted.build([history()], END_TS, "period", top_k=5)
    session = events([(7, 1, 0, 0), (7, 2, 5, 0)])
    out = covisit_weighted.candidates(session, matrix, n=2)
    assert len(out) <= 2 and not out.duplicated(["session", "aid"]).any()


def test_leakage_future_aid_of_the_session_is_not_a_candidate():
    matrix = covisit_weighted.build([history()], END_TS, "type", top_k=5)  # aid 99 never in history
    full = events([(7, 1, 0, 0), (7, 2, 5, 0), (7, 99, 8, 0)])
    prefix = {col: values[:2] for col, values in full.items()}
    assert 99 not in covisit_weighted.candidates(prefix, matrix, n=10)["aid"].tolist()
    assert 99 not in visited.candidates(prefix, n=10)["aid"].tolist()


def test_leakage_matrix_ignores_events_outside_the_given_history():
    later = events([(50, 1, 5000, 0), (50, 99, 5010, 0)])
    before = covisit_weighted.build([history()], END_TS, "period", top_k=5)
    assert 99 not in before["neighbors"]
    assert 99 in covisit_weighted.build([history(), later], END_TS, "period", top_k=5)["neighbors"]


def test_sources_do_not_depend_on_other_sessions_in_the_chunk():
    matrix = covisit_weighted.build([history()], END_TS, "type", top_k=5)
    alone = events([(7, 1, 0, 0), (7, 2, 5, 0)])
    other = events([(8, 3, 0, 0), (8, 4, 5, 0)])
    mixed = {col: np.concatenate([alone[col], other[col]]) for col in alone}
    for build in (lambda e: visited.candidates(e, 10), lambda e: covisit_weighted.candidates(e, matrix, 10)):
        assert ranked(build(alone), 7) == ranked(build(mixed), 7)


def test_merge_interleaves_dedups_and_fills_last():
    first = pd.DataFrame({"session": [1, 1], "aid": [3, 4]}).astype("int32")
    second = pd.DataFrame({"session": [1, 1, 1], "aid": [5, 3, 6]}).astype("int32")
    fill = pd.DataFrame({"session": [1, 1, 1], "aid": [7, 3, 8]}).astype("int32")
    out = pool.merge([first, second], 5, [fill])
    assert ranked(out, 1) == [3, 5, 4, 6, 7]


def test_generate_pads_with_popular_aids_and_keeps_n_distinct():
    ev = events([(1, 5, 10, 0), (2, 6, 10, 0)])
    popular = np.arange(100, 110, dtype=np.int32)
    out = pool.generate(ev, [lambda e: visited.candidates(e, 5)], 6, popular)
    assert ranked(out, 1) == [5, 100, 101, 102, 103, 104] and len(out) == 12
    assert not out.duplicated(["session", "aid"]).any()


def test_popular_aids_sums_types():
    counts = [np.array([0, 5, 1]), np.array([0, 0, 9]), np.array([1, 0, 0])]
    assert pool.popular_aids(counts, 2).tolist() == [2, 1]
