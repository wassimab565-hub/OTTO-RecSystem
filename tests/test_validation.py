import numpy as np
import pandas as pd

from otto.data import split
from otto.evaluation.metrics import evaluate

SPLIT_TS = 1000


def events(rows):
    session, aid, ts, kind = (np.array(col) for col in zip(*rows))
    return {"session": session.astype(np.int32), "aid": aid.astype(np.int32),
            "ts": ts.astype(np.int32), "type": kind.astype(np.int8)}


def labels_of(labels, session):
    rows = labels[labels["session"] == session]
    return {t: set(g["aid"]) for t, g in rows.groupby("type")}


# Official example session of the OTTO README: (aid, type) in order, type 0/1/2 = click/cart/order
EXAMPLE = [(0, 0), (1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (4, 0), (2, 2), (3, 2)]


def example_session():
    return events([(7, aid, 10 + i, kind) for i, (aid, kind) in enumerate(EXAMPLE)])


def test_official_example_labels():
    expected = {
        1: {0: {1}, 1: {2, 3}, 2: {2, 3}},
        3: {0: {3}, 1: {2, 3}, 2: {2, 3}},
        4: {0: {3}, 1: {3}, 2: {2, 3}},
        7: {2: {2, 3}},
        8: {2: {3}},
    }
    for cut, labels in expected.items():
        inputs, got = split.split_at_cut(example_session(), np.array([cut]))
        assert len(inputs["session"]) == cut
        assert labels_of(got, 7) == labels


def test_click_on_aid_zero_is_a_label():
    session = events([(1, 5, 10, 0), (1, 0, 11, 0)])
    _, labels = split.split_at_cut(session, np.array([1]))
    assert labels_of(labels, 1) == {0: {0}}


def test_train_period_has_no_event_from_the_validation_week():
    part = events([
        (1, 1, 100, 0), (1, 2, 200, 0), (1, 3, 1500, 0),   # starts before the cut: trimmed
        (2, 4, 999, 0), (2, 5, 1000, 0),                    # only one event before the cut: dropped
        (3, 6, 1001, 0), (3, 7, 1002, 0),                   # starts after the cut: not train
    ])
    train = split.train_part(part, SPLIT_TS)
    assert train["session"].tolist() == [1, 1]
    assert (train["ts"] < SPLIT_TS).all()


def test_validation_sessions_start_after_cut_and_use_known_aids_only():
    part = events([
        (1, 1, 100, 0), (1, 2, 1500, 0),                    # starts before the cut: not validation
        (2, 3, 1001, 0), (2, 99, 1002, 0), (2, 4, 1003, 0), (2, 5, 1004, 0),
        (3, 99, 1005, 0), (3, 3, 1006, 0),                  # one known event left: dropped
    ])
    known = np.zeros(10, dtype=bool)
    known[[3, 4, 5]] = True
    inputs, labels = split.val_part(part, SPLIT_TS, known)
    assert set(inputs["session"]) == {2}
    assert 99 not in inputs["aid"] and 99 not in labels["aid"].values


def test_input_is_a_prefix_and_labels_come_only_from_later_events():
    rng = np.random.default_rng(0)
    rows = []
    for session in range(200):
        for i in range(int(rng.integers(2, 30))):
            rows.append((session, int(rng.integers(0, 50)), 2000 + i, int(rng.integers(0, 3))))
    full = events(rows)
    inputs, labels = split.cut_sessions(full)
    for session in range(200):
        original = full["aid"][full["session"] == session]
        kept = inputs["aid"][inputs["session"] == session]
        assert 1 <= len(kept) <= len(original) - 1
        assert (kept == original[: len(kept)]).all()
        later = original[len(kept):]
        assert set(labels[labels["session"] == session]["aid"]) <= set(later)


def test_ground_truth_as_predictions_gives_recall_one():
    rng = np.random.default_rng(1)
    rows = [(s, int(rng.integers(0, 50)), 2000 + i, int(rng.integers(0, 3)))
            for s in range(300) for i in range(int(rng.integers(2, 40)))]
    _, labels = split.cut_sessions(events(rows))
    scores = evaluate(labels, labels)
    assert scores["total"] == 1.0


def test_hash_is_deterministic_and_sampling_fraction_is_close():
    session = np.arange(200_000, dtype=np.int32)
    assert (split.hash_uniform(session, 1) == split.hash_uniform(session, 1)).all()
    chunked = np.concatenate([split.sample_mask(c, 0.1) for c in np.array_split(session, 7)])
    assert (chunked == split.sample_mask(session, 0.1)).all()
    assert abs(chunked.mean() - 0.1) < 0.005


def test_cut_does_not_depend_on_the_sample():
    session = np.arange(100_000, dtype=np.int32)
    sampled = split.sample_mask(session, 0.1)
    cut_uniform = split.hash_uniform(session, split.config.SEED)[sampled]
    assert abs(cut_uniform.mean() - 0.5) < 0.02
