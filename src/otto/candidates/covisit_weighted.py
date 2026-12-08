import numpy as np
import pandas as pd

from otto.candidates import baselines, covisitation

KEY_BITS, KEY_MASK = covisitation.KEY_BITS, covisitation.KEY_MASK
TYPE_WEIGHT = np.array([1.0, 6.0, 3.0], dtype=np.float32)  # click, cart, order (experimental)
PERIOD_BOOST = 3.0  # a pair of the last days weighs 1 + PERIOD_BOOST, the oldest 1
SPAN = 21 * 86400  # seconds before end_ts over which the period weight grows
WINDOW = covisitation.WINDOW
MAX_GAP = covisitation.MAX_GAP
TOP_K = 100  # neighbours kept per aid
N_CHUNKS = 4  # aid ranges processed separately to limit memory
SEEDS = 20  # last distinct aids of a session used to look up neighbours
SCHEMES = ("period", "type")


def pair_weights(events, end_ts, scheme, window=WINDOW, max_gap=MAX_GAP):
    """Pair keys (x << KEY_BITS | y), both directions, with a weight per pair.

    period: weight grows with the time of the later event; type: weight of the neighbour's event type.
    """
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {SCHEMES}")
    session, ts, kind = events["session"], events["ts"], events["type"]
    aid = events["aid"].astype(np.int64)
    keys, weights = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.float32)]
    for offset in range(1, window):
        close = (session[offset:] == session[:-offset]) & (ts[offset:] - ts[:-offset] <= max_gap)
        i = np.flatnonzero(close)
        i = i[aid[i] != aid[i + offset]]
        x, y = aid[i], aid[i + offset]
        if scheme == "period":
            age = (ts[i + offset].astype(np.float64) - (end_ts - SPAN)) / SPAN
            w_xy = w_yx = (1 + PERIOD_BOOST * np.clip(age, 0, 1)).astype(np.float32)
        else:
            w_xy, w_yx = TYPE_WEIGHT[kind[i + offset]], TYPE_WEIGHT[kind[i]]
        keys += [(x << KEY_BITS) | y, (y << KEY_BITS) | x]
        weights += [w_xy, w_yx]
    return np.concatenate(keys), np.concatenate(weights)


def merge(old, new):
    """Sum the weights of equal keys; output sorted by key."""
    keys = np.concatenate([old[0], new[0]])
    weights = np.concatenate([old[1], new[1]])
    if not len(keys):
        return keys, weights
    order = np.argsort(keys, kind="stable")
    keys, weights = keys[order], weights[order]
    first = np.flatnonzero(np.concatenate(([True], keys[1:] != keys[:-1])))
    return keys[first], np.add.reduceat(weights, first, dtype=np.float64).astype(np.float32)


def prune(keys, weights, top_k):
    """Keep the top_k pairs of each x; output sorted by x, then by weight descending."""
    x = keys >> KEY_BITS
    order = np.lexsort((-weights, x))
    keys, weights, x = keys[order], weights[order], x[order]
    keep = covisitation.rank_in_group(x) < top_k
    return keys[keep], weights[keep]


def to_matrix(chunks, top_k):
    keys = np.concatenate([k for k, _ in chunks])
    weights = np.concatenate([w for _, w in chunks])
    x, y = keys >> KEY_BITS, keys & KEY_MASK
    rank = covisitation.rank_in_group(x)
    n_aids = int(x.max()) + 1
    neighbors = np.full((n_aids, top_k), -1, dtype=np.int32)
    matrix_weights = np.zeros((n_aids, top_k), dtype=np.float32)
    neighbors[x, rank] = y
    matrix_weights[x, rank] = weights
    return {"neighbors": neighbors, "weights": matrix_weights}


def build(parts, end_ts, scheme, top_k=TOP_K, n_chunks=N_CHUNKS, window=WINDOW, max_gap=MAX_GAP):
    """Weighted co-visitation matrix from the given history only (end_ts = last history timestamp)."""
    empty = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32))
    chunks = [empty] * n_chunks
    for index, part in enumerate(parts):
        if not len(part["session"]):
            continue
        keys, weights = pair_weights(covisitation.last_events(part, window), end_ts, scheme, window, max_gap)
        chunk_of = ((keys >> KEY_BITS) * n_chunks) >> KEY_BITS
        for chunk in range(n_chunks):
            picked = chunk_of == chunk
            chunks[chunk] = prune(*merge(chunks[chunk], (keys[picked], weights[picked])), top_k)
        print(f"part {index + 1}: {sum(len(k) for k, _ in chunks):,} pairs kept")
    return to_matrix(chunks, top_k)


def candidates(events, matrix, n, n_seeds=SEEDS):
    """Neighbours of the last distinct aids of each session, weights summed with a recency factor."""
    seeds = baselines.last_aids(events, n_seeds)
    seeds = seeds[seeds["aid"] < len(matrix["neighbors"])]
    recency = (1.0 / (1 + seeds.groupby("session", sort=False).cumcount().to_numpy())).astype(np.float32)
    rows = seeds["aid"].to_numpy()
    neighbors = matrix["neighbors"][rows]
    score = matrix["weights"][rows] * recency[:, None]
    valid = (neighbors >= 0).ravel()
    frame = pd.DataFrame(
        {
            "session": np.repeat(seeds["session"].to_numpy(), neighbors.shape[1])[valid],
            "aid": neighbors.ravel()[valid],
            "score": score.ravel()[valid],
        }
    )
    frame = frame.groupby(["session", "aid"], as_index=False)["score"].sum()
    frame = frame.sort_values(["session", "score", "aid"], ascending=[True, False, True])
    return frame.groupby("session", sort=False).head(n).reset_index(drop=True)
