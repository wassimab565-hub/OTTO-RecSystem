import numpy as np
import pandas as pd

from otto.data import split
from otto.evaluation import metrics, validation

NS = (20, 50, 100, 150, 200)


def keys(session, aid):
    return (session.astype(np.int64) << 32) | aid.astype(np.int64)


def count_hits(labels, candidates, ns=NS):
    """Per type: (hits at each N, total labels). Candidates: session, aid, best first, no duplicates."""
    max_n = max(ns)
    session = candidates["session"].to_numpy()
    _, starts, session_idx = split.session_layout(session)
    rank = np.arange(len(session)) - starts[session_idx]
    keep = rank < max_n
    cand_keys = keys(session[keep], candidates["aid"].to_numpy()[keep])
    rank = rank[keep]
    counts = {}
    for name, type_id in metrics.TYPE_IDS.items():
        wanted = labels[labels["type"] == type_id]
        label_keys = np.sort(keys(wanted["session"].to_numpy(), wanted["aid"].to_numpy()))
        per_rank = np.bincount(rank[np.isin(cand_keys, label_keys)], minlength=max_n)
        cumulative = np.cumsum(per_rank)
        counts[name] = (np.array([cumulative[n - 1] for n in ns], dtype=np.int64), len(label_keys))
    return counts


def score(generate, ns=NS, fraction=None, chunk_sessions=50_000):
    """Recall@N per type of generate(events) on the validation split, plus candidates per session."""
    hits = {name: np.zeros(len(ns), dtype=np.int64) for name in metrics.TYPE_IDS}
    totals = dict.fromkeys(metrics.TYPE_IDS, 0)
    n_sessions = n_candidates = 0
    for inputs, labels in zip(split.iter_split("val_input", fraction),
                              split.iter_split("val_labels", fraction)):
        labels = pd.DataFrame(labels)
        for chunk in validation.iter_chunks(inputs, chunk_sessions):
            sessions = np.unique(chunk["session"])
            candidates = generate(chunk)
            counts = count_hits(labels[labels["session"].isin(sessions)], candidates, ns)
            for name, (chunk_hits, total) in counts.items():
                hits[name] += chunk_hits
                totals[name] += total
            n_sessions += len(sessions)
            n_candidates += min(len(candidates), len(sessions) * max(ns))
    table = pd.DataFrame(
        {name: hits[name] / max(totals[name], 1) for name in metrics.TYPE_IDS}, index=list(ns)
    )
    table["total"] = sum(metrics.WEIGHTS[name] * table[name] for name in metrics.TYPE_IDS)
    table.index.name = "N"
    return table, {"sessions": n_sessions, "candidates_per_session": n_candidates / n_sessions}
