import numpy as np
import pandas as pd

from otto.candidates import baselines
from otto.data import load

FILL_OFFSET = 1_000_000  # fill sources come after every other source


def popular_aids(counts, k):
    """Top-k aids over the three event types together (counts: list of 3 arrays)."""
    total = np.zeros(0, dtype=np.int64)
    for per_type in counts:
        total = load.add_counts(total, per_type)
    return np.argsort(-total, kind="stable")[:k].astype(np.int32)


def merge(sources, n, fills=()):
    """Interleave ranked sources (first ranks of all sources first), then each fill in turn; keep n distinct aids."""
    frames = []
    ranked = [(f, 0) for f in sources] + [(f, FILL_OFFSET * (k + 1)) for k, f in enumerate(fills)]
    for frame, offset in ranked:
        position = frame.groupby("session", sort=False).cumcount().to_numpy() + offset
        frames.append(
            pd.DataFrame({"session": frame["session"].to_numpy(), "aid": frame["aid"].to_numpy(),
                          "position": position, "priority": len(frames)})
        )
    merged = pd.concat(frames, ignore_index=True)
    merged = merged.sort_values(["session", "position", "priority"], kind="stable")
    merged = merged.drop_duplicates(["session", "aid"])
    return merged.groupby("session", sort=False).head(n)[["session", "aid"]].reset_index(drop=True)


def with_sources(merged, named_sources):
    """Add the position in the pool and, per source, its rank and score (NaN when the source lacks the aid)."""
    out = merged.copy()
    out["pool_rank"] = out.groupby("session", sort=False).cumcount().to_numpy().astype(np.int16)
    for name, frame in named_sources.items():
        columns = {
            "session": frame["session"].to_numpy(),
            "aid": frame["aid"].to_numpy(),
            f"{name}_rank": frame.groupby("session", sort=False).cumcount().to_numpy().astype(np.float32),
        }
        if "score" in frame:
            columns[f"{name}_score"] = frame["score"].to_numpy().astype(np.float32)
        out = out.merge(pd.DataFrame(columns), on=["session", "aid"], how="left")
    return out


def generate(events, builders, n, popular, fill_builders=(), names=None):
    """Merged list of builders (events -> ranked frame), then fill_builders, then popular aids.

    With names (one per builder, then one per fill builder) the result also carries the pool position
    and the rank and score of each candidate in every source, popularity included.
    """
    sessions = np.unique(events["session"])
    sources = [build(events) for build in builders]
    fills = [build(events) for build in fill_builders]
    popularity = baselines.popularity_frame(sessions, popular)
    merged = merge(sources, n, fills + [popularity])
    if names is None:
        return merged
    if len(names) != len(sources) + len(fills):
        raise ValueError("one name per builder and fill builder")
    named = dict(zip(names, sources + fills))
    if len(popular):
        named["popular"] = popularity
    return with_sources(merged, named)