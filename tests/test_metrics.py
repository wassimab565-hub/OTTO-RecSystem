import pandas as pd
import pytest

from otto.evaluation.metrics import evaluate


def table(rows):
    return pd.DataFrame(rows, columns=["session", "type", "aid"])


def test_perfect_predictions_give_recall_one():
    labels = table([(1, 0, 7), (1, 1, 2), (1, 1, 3), (1, 2, 2), (2, 2, 9)])
    scores = evaluate(labels, labels)
    assert scores["clicks"] == scores["carts"] == scores["orders"] == 1.0
    assert scores["total"] == pytest.approx(1.0)


def test_partial_hits_and_weights():
    labels = table([(1, 0, 7), (2, 1, 2), (2, 1, 3), (2, 1, 4), (3, 2, 5)])
    predictions = table([(1, 0, 8), (2, 1, 2), (2, 1, 3), (2, 1, 9), (3, 2, 5)])
    scores = evaluate(labels, predictions)
    assert scores["clicks"] == 0.0
    assert scores["carts"] == pytest.approx(2 / 3)
    assert scores["orders"] == 1.0
    assert scores["total"] == pytest.approx(0.3 * 2 / 3 + 0.6)


def test_more_than_20_labels_can_still_reach_one():
    labels = table([(1, 1, aid) for aid in range(30)])
    predictions = table([(1, 1, aid) for aid in range(20)])
    assert evaluate(labels, predictions)["carts"] == 1.0


def test_only_first_20_predictions_count():
    labels = table([(1, 0, 25)])
    predictions = table([(1, 0, aid) for aid in range(26)])
    assert evaluate(labels, predictions)["clicks"] == 0.0


def test_duplicate_predictions_are_counted_once():
    labels = table([(1, 1, 2), (1, 1, 3)])
    predictions = table([(1, 1, 2), (1, 1, 2), (1, 1, 2)])
    assert evaluate(labels, predictions)["carts"] == pytest.approx(0.5)


def test_missing_session_counts_as_zero_hits_but_stays_in_denominator():
    labels = table([(1, 1, 2), (2, 1, 3)])
    predictions = table([(1, 1, 2)])
    assert evaluate(labels, predictions)["carts"] == pytest.approx(0.5)


def test_sessions_without_a_label_type_are_ignored_for_that_type():
    labels = table([(1, 1, 2)])
    predictions = table([(1, 1, 2), (1, 2, 9), (2, 0, 4)])
    scores = evaluate(labels, predictions)
    assert scores["carts"] == 1.0
    assert scores["orders"] == 0.0 and scores["clicks"] == 0.0
