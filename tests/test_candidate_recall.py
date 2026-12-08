import numpy as np
import pandas as pd
import pytest

from otto.evaluation import candidate_recall


def table(rows, columns):
    return pd.DataFrame(rows, columns=columns).astype("int32")


def test_recall_at_n_counts_each_rank_once():
    labels = table([(1, 0, 5), (1, 1, 6), (1, 1, 7)], ["session", "type", "aid"])
    candidates = table([(1, 9), (1, 5), (1, 6), (1, 8), (1, 7)], ["session", "aid"])
    counts = candidate_recall.count_hits(labels, candidates, ns=(1, 2, 3, 5))
    assert counts["clicks"][0].tolist() == [0, 1, 1, 1] and counts["clicks"][1] == 1
    assert counts["carts"][0].tolist() == [0, 0, 1, 2] and counts["carts"][1] == 2
    assert counts["orders"][0].tolist() == [0, 0, 0, 0] and counts["orders"][1] == 0


def test_no_cap_at_20_labels_and_sessions_are_independent():
    labels = table([(1, 1, a) for a in range(30)] + [(2, 1, 5)], ["session", "type", "aid"])
    candidates = table([(1, a) for a in range(30)] + [(2, a) for a in range(10)], ["session", "aid"])
    hits, total = candidate_recall.count_hits(labels, candidates, ns=(20, 30))["carts"]
    assert total == 31 and hits.tolist() == [20 + 1, 30 + 1]


def test_session_without_candidates_keeps_its_labels_in_the_total():
    labels = table([(1, 1, 5), (2, 1, 6)], ["session", "type", "aid"])
    candidates = table([(1, 5)], ["session", "aid"])
    hits, total = candidate_recall.count_hits(labels, candidates, ns=(5,))["carts"]
    assert hits.tolist() == [1] and total == 2


def test_same_aid_in_two_sessions_is_not_mixed_up():
    labels = table([(1, 1, 5)], ["session", "type", "aid"])
    candidates = table([(1, 4), (2, 5)], ["session", "aid"])
    assert candidate_recall.count_hits(labels, candidates, ns=(5,))["carts"][0].tolist() == [0]
