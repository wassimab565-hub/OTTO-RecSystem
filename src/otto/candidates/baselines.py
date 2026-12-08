import numpy as np
import pandas as pd

from otto.data import load

K = 20
N_TYPES = 3


def popularity_counts(parts, end_ts, recent_days):
    """Event counts per type and aid, over all history and over the last recent_days."""
    since = end_ts - recent_days * load.SECONDS_PER_DAY
    counts = {name: [np.zeros(0, dtype=np.int64) for _ in range(N_TYPES)] for name in ("all", "recent")}
    for part in parts:
        recent = part["ts"] >= since
        for kind in range(N_TYPES):
            of_type = part["type"] == kind
            counts["all"][kind] = load.add_counts(counts["all"][kind], np.bincount(part["aid"][of_type]))
            counts["recent"][kind] = load.add_counts(
                counts["recent"][kind], np.bincount(part["aid"][of_type & recent])
            )
    return counts


def top_aids(counts, k=K):
    """Top-k aids of each type (list of 3 arrays), most popular first."""
    return [np.argsort(-c, kind="stable")[:k].astype(np.int32) for c in counts]


def popularity_frame(sessions, aids):
    """The same ranked aids for every session."""
    return pd.DataFrame({"session": np.repeat(sessions, len(aids)), "aid": np.tile(aids, len(sessions))})


def last_aids(events, k=K):
    """Distinct aids of each session, most recent first."""
    frame = pd.DataFrame({"session": events["session"][::-1], "aid": events["aid"][::-1]})
    frame = frame.drop_duplicates(["session", "aid"]).sort_values("session", kind="stable")
    return frame.groupby("session", sort=False).head(k).reset_index(drop=True)


def fill(sources, k=K):
    """Concatenate ranked sources in priority order; keep the first k distinct aids per session."""
    frames = []
    for priority, frame in enumerate(sources):
        position = frame.groupby("session", sort=False).cumcount()
        frames.append(frame.assign(priority=priority, position=position))
    merged = pd.concat(frames, ignore_index=True).sort_values(["session", "priority", "position"])
    merged = merged.drop_duplicates(["session", "aid"])
    return merged.groupby("session", sort=False).head(k)[["session", "aid"]].reset_index(drop=True)


def to_predictions(ranked_by_type):
    frames = [frame.assign(type=np.int8(kind)) for kind, frame in enumerate(ranked_by_type)]
    return pd.concat(frames, ignore_index=True)[["session", "type", "aid"]]


def predict_popularity(events, top):
    sessions = np.unique(events["session"])
    return to_predictions([popularity_frame(sessions, top[kind]) for kind in range(N_TYPES)])


def predict_last(events, top=None):
    """Last interactions; filled with popularity when top is given."""
    sessions = np.unique(events["session"])
    last = last_aids(events)
    ranked = []
    for kind in range(N_TYPES):
        sources = [last] if top is None else [last, popularity_frame(sessions, top[kind])]
        ranked.append(fill(sources))
    return to_predictions(ranked)
