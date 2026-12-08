import pandas as pd

K = 20
TYPE_IDS = {"clicks": 0, "carts": 1, "orders": 2}
WEIGHTS = {"clicks": 0.10, "carts": 0.30, "orders": 0.60}


def top_k(predictions, k=K):
    """First k predictions per (session, type) in row order, duplicates counted once."""
    top = predictions.groupby(["session", "type"], sort=False).head(k)
    return top.drop_duplicates(["session", "type", "aid"])


def count_hits(labels, predictions, k=K):
    """Hits and total per event type; both tables have columns session, type, aid."""
    hits = top_k(predictions, k).merge(labels, on=["session", "type", "aid"])
    per_label = labels.groupby(["session", "type"]).size().clip(upper=k)
    counts = {}
    for name, type_id in TYPE_IDS.items():
        total = per_label[per_label.index.get_level_values("type") == type_id].sum()
        counts[name] = (int((hits["type"] == type_id).sum()), int(total))
    return counts


def scores_from_counts(counts):
    scores = {name: hits / total if total else 0.0 for name, (hits, total) in counts.items()}
    scores["total"] = sum(WEIGHTS[name] * scores[name] for name in TYPE_IDS)
    return scores


def evaluate(labels, predictions, k=K):
    return scores_from_counts(count_hits(labels, predictions, k))

