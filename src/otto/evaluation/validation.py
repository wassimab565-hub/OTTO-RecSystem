import numpy as np
import pandas as pd

from otto.data import split
from otto.evaluation import metrics


def iter_chunks(events, n_sessions):
    """Slices of a part with at most n_sessions whole sessions."""
    lengths, starts, _ = split.session_layout(events["session"])
    for first in range(0, len(lengths), n_sessions):
        last = min(first + n_sessions, len(lengths)) - 1
        low, high = starts[first], starts[last] + lengths[last]
        yield {col: values[low:high] for col, values in events.items()}


def score(predict, fraction=None, chunk_sessions=100_000, role=None, scale=1.0):
    """Weighted Recall@20 of predict(events) on the validation split (or on the sessions of a ranker role)."""
    counts = {name: [0, 0] for name in metrics.TYPE_IDS}
    inputs_parts = split.iter_split("val_input", fraction, role, scale)
    labels_parts = split.iter_split("val_labels", fraction, role, scale)
    for inputs, labels in zip(inputs_parts, labels_parts):
        labels = pd.DataFrame(labels)
        for chunk in iter_chunks(inputs, chunk_sessions):
            chunk_labels = labels[labels["session"].isin(np.unique(chunk["session"]))]
            for name, (hits, total) in metrics.count_hits(chunk_labels, predict(chunk)).items():
                counts[name][0] += hits
                counts[name][1] += total
    return metrics.scores_from_counts({name: tuple(pair) for name, pair in counts.items()})
