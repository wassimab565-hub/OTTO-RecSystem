import numpy as np

from otto.data import split
from otto.models import nn_data

WINDOW = 5


def events(rows):
    session, aid, ts, kind = (np.array(col) for col in zip(*rows))
    return {"session": session.astype(np.int32), "aid": aid.astype(np.int32),
            "ts": ts.astype(np.int32), "type": kind.astype(np.int8)}


def sessions(n_sessions=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = [(s, int(rng.integers(0, 40)), 1000 + 60 * i, int(rng.integers(0, 3)))
            for s in range(n_sessions) for i in range(int(rng.integers(2, 40)))]
    return events(rows)


def expected_cut(session, length):
    uniform = split.hash_uniform(np.array([session], dtype=np.int32), nn_data.CUT_SALT)[0]
    return min(1 + int(uniform * (length - 1)), length - 1)


def test_input_is_the_right_aligned_last_events_before_the_cut():
    part = sessions()
    pairs = nn_data.build_pairs(part, window=WINDOW)
    for row, session in enumerate(pairs["session"]):
        original = part["aid"][part["session"] == session] + 1
        cut = expected_cut(session, len(original))
        before = original[max(0, cut - WINDOW):cut]
        tokens = pairs["tokens"][row]
        assert 1 <= cut <= len(original) - 1
        assert tokens[WINDOW - len(before):].tolist() == before.tolist()
        assert (tokens[:WINDOW - len(before)] == nn_data.PAD).all()


def test_positives_are_the_first_distinct_aids_after_the_cut():
    part = sessions()
    pairs = nn_data.build_pairs(part, window=WINDOW)
    for row, session in enumerate(pairs["session"]):
        original = part["aid"][part["session"] == session] + 1
        after = original[expected_cut(session, len(original)):][:nn_data.FUTURE_SPAN]
        wanted = list(dict.fromkeys(after.tolist()))[:nn_data.N_POSITIVES]
        got = [p for p in pairs["positives"][row].tolist() if p != nn_data.PAD]
        assert got == wanted and len(got) >= 1


def test_changing_future_events_changes_positives_but_never_the_input():
    part = sessions(50)
    pairs = nn_data.build_pairs(part, window=WINDOW)
    changed = {key: values.copy() for key, values in part.items()}
    session = 3
    mask = np.flatnonzero(part["session"] == session)
    cut = expected_cut(session, len(mask))
    changed["aid"][mask[cut:]] = 999
    again = nn_data.build_pairs(changed, window=WINDOW)
    row = np.flatnonzero(pairs["session"] == session)[0]
    assert (again["tokens"][row] == pairs["tokens"][row]).all()
    assert (again["ts"][row] == pairs["ts"][row]).all()
    assert 1000 in again["positives"][row] and 1000 not in pairs["positives"][row]


def test_pairs_are_deterministic_and_do_not_depend_on_other_sessions():
    part = sessions(60)
    first = nn_data.build_pairs(part, window=WINDOW)
    again = nn_data.build_pairs(part, window=WINDOW)
    assert (first["tokens"] == again["tokens"]).all()
    one = {key: values[part["session"] == 7] for key, values in part.items()}
    alone = nn_data.build_pairs(one, window=WINDOW)
    row = np.flatnonzero(first["session"] == 7)[0]
    assert (alone["tokens"][0] == first["tokens"][row]).all()
    assert (alone["positives"][0] == first["positives"][row]).all()


def test_session_inputs_use_the_whole_given_session_and_pad_on_the_left():
    part = events([(1, 5, 100, 0), (1, 6, 200, 1), (2, 7, 100, 0)])
    out = nn_data.session_inputs(part, window=3)
    assert out["tokens"].tolist() == [[0, 6, 7], [0, 0, 8]]
    assert out["types"][0].tolist() == [0, 0, 1]


def test_time_features_hour_gap_and_padding():
    tokens = np.array([[0, 6, 7]], dtype=np.int32)
    ts = np.array([[0, 6 * 3600, 6 * 3600 + 59]], dtype=np.int32)
    features = nn_data.time_features(tokens, ts)
    assert features.shape == (1, 3, 3)
    assert (features[0, 0] == 0).all()
    assert np.allclose(features[0, 1], [1.0, 0.0, 0.0], atol=1e-6)
    assert np.isclose(features[0, 2, 2], np.log1p(59), atol=1e-5)
