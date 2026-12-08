import numpy as np
import pandas as pd

from otto.candidates import baselines
from otto.data import split

KEY_BITS = 21  # aids are below 2**21 (OTTO has 1,855,603 items)
KEY_MASK = (1 << KEY_BITS) - 1
INT32_MAX = 2**31 - 1
WINDOW = 20  # only the last events of each session are paired
MAX_GAP = 24 * 3600  # two events are paired only if less than a day apart (seconds)
TOP_K = 40  # neighbours kept per aid
N_CHUNKS = 4  # aid ranges processed separately to limit memory
SEEDS = 10  # last distinct aids of a session used to look up neighbours


def last_events(part, window=WINDOW):
    lengths, starts, session_idx = split.session_layout(part["session"])
    position = np.arange(len(session_idx)) - starts[session_idx]
    from_end = lengths[session_idx] - 1 - position
    return split.select(part, from_end < window)


def pair_keys(events, window=WINDOW, max_gap=MAX_GAP):
    """Keys (x << KEY_BITS | y) of close pairs of different aids in a session, both directions."""
    session, ts = events["session"], events["ts"]
    aid = events["aid"].astype(np.int64)
    keys = [np.zeros(0, dtype=np.int64)]
    for offset in range(1, window):
        close = (session[offset:] == session[:-offset]) & (ts[offset:] - ts[:-offset] <= max_gap)
        x, y = aid[:-offset][close], aid[offset:][close]
        different = x != y
        x, y = x[different], y[different]
        keys += [(x << KEY_BITS) | y, (y << KEY_BITS) | x]
    return np.concatenate(keys)


def merge_counts(old, new):
    keys = np.concatenate([old[0], new[0]])
    counts = np.concatenate([old[1], new[1]])
    if not len(keys):
        return keys, counts
    order = np.argsort(keys, kind="stable")
    keys, counts = keys[order], counts[order]
    first = np.flatnonzero(np.concatenate(([True], keys[1:] != keys[:-1])))
    return keys[first], np.add.reduceat(counts, first).astype(np.int32)


def rank_in_group(x):
    """Position of each row inside its run of equal x (x is sorted)."""
    if not len(x):
        return x
    start = np.flatnonzero(np.concatenate(([True], x[1:] != x[:-1])))
    size = np.diff(np.append(start, len(x)))
    return np.arange(len(x)) - np.repeat(start, size)


def prune(keys, counts, top_k=TOP_K):
    """Keep the top_k pairs of each x; output is sorted by x, then by count descending."""
    x = keys >> KEY_BITS
    order = np.argsort((x << 32) | (INT32_MAX - counts.astype(np.int64)), kind="stable")
    keys, counts, x = keys[order], counts[order], x[order]
    keep = rank_in_group(x) < top_k
    return keys[keep], counts[keep]


def to_matrix(chunks, top_k):
    keys = np.concatenate([k for k, _ in chunks])
    counts = np.concatenate([c for _, c in chunks])
    x, y = keys >> KEY_BITS, keys & KEY_MASK
    rank = rank_in_group(x)
    n_aids = int(x.max()) + 1
    neighbors = np.full((n_aids, top_k), -1, dtype=np.int32)
    weights = np.zeros((n_aids, top_k), dtype=np.int32)
    neighbors[x, rank] = y
    weights[x, rank] = counts
    return {"neighbors": neighbors, "weights": weights}


def build(parts, window=WINDOW, max_gap=MAX_GAP, top_k=TOP_K, n_chunks=N_CHUNKS):
    """Co-visitation matrix: top_k neighbours per aid with pair counts, from the given history only."""
    chunks = [(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int32)) for _ in range(n_chunks)]
    for index, part in enumerate(parts):
        if not len(part["session"]):
            continue
        keys = pair_keys(last_events(part, window), window, max_gap)
        chunk_of = ((keys >> KEY_BITS) * n_chunks) >> KEY_BITS
        for chunk in range(n_chunks):
            unique, counts = np.unique(keys[chunk_of == chunk], return_counts=True)
            merged = merge_counts(chunks[chunk], (unique, counts.astype(np.int32)))
            chunks[chunk] = prune(*merged, top_k)
        print(f"part {index + 1}: {sum(len(k) for k, _ in chunks):,} pairs kept")
    return to_matrix(chunks, top_k)


def save(matrix, path):
    np.savez(path, **matrix)


def load(path):
    with np.load(path) as f:
        return {name: f[name] for name in f.files}


def candidates(events, matrix, n_seeds=SEEDS, k=baselines.K):
    """Neighbours of the last distinct aids of each session, summed with recency weights."""
    seeds = baselines.last_aids(events, n_seeds)
    seeds = seeds[seeds["aid"] < len(matrix["neighbors"])]
    weight = 1.0 / (1 + seeds.groupby("session", sort=False).cumcount().to_numpy())
    neighbors = matrix["neighbors"][seeds["aid"].to_numpy()]
    score = matrix["weights"][seeds["aid"].to_numpy()] * weight[:, None]
    valid = neighbors >= 0
    frame = pd.DataFrame(
        {
            "session": np.repeat(seeds["session"].to_numpy(), neighbors.shape[1])[valid.ravel()],
            "aid": neighbors.ravel()[valid.ravel()],
            "score": score.ravel()[valid.ravel()],
        }
    )
    frame = frame.groupby(["session", "aid"], as_index=False)["score"].sum()
    frame = frame.sort_values(["session", "score"], ascending=[True, False])
    return frame.groupby("session", sort=False).head(k)[["session", "aid"]].reset_index(drop=True)


def predict(events, matrix, top, with_last=True):
    """Last interactions (optional), then co-visitation candidates, then popularity."""
    sessions = np.unique(events["session"])
    sources = [baselines.last_aids(events)] if with_last else []
    sources.append(candidates(events, matrix))
    ranked = [
        baselines.fill(sources + [baselines.popularity_frame(sessions, top[kind])])
        for kind in range(baselines.N_TYPES)
    ]
    return baselines.to_predictions(ranked)
