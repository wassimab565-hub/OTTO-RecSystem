import numpy as np
import pandas as pd

from otto.data import split


def session_features(events):
    """One row per session, from its input events only: length, duplication, types, timing."""
    lengths, starts, session_idx = split.session_layout(events["session"])
    ends = starts + lengths - 1
    ts, kind = events["ts"].astype(np.int64), events["type"]
    n_sessions = len(lengths)
    pairs = pd.DataFrame({"s": session_idx, "aid": events["aid"]}).drop_duplicates()
    distinct = np.bincount(pairs["s"], minlength=n_sessions)
    gap = np.full(n_sessions, np.nan)
    has_two = lengths > 1
    gap[has_two] = ts[ends[has_two]] - ts[ends[has_two] - 1]
    out = pd.DataFrame(
        {
            "session": events["session"][starts],
            "s_len": lengths,
            "s_distinct": distinct,
            "s_dup_rate": 1 - distinct / lengths,
            "s_clicks": np.bincount(session_idx[kind == 0], minlength=n_sessions),
            "s_carts": np.bincount(session_idx[kind == 1], minlength=n_sessions),
            "s_orders": np.bincount(session_idx[kind == 2], minlength=n_sessions),
            "s_duration": ts[ends] - ts[starts],
            "s_gap_last": gap,
            "s_last_hour": (ts[ends] % 86400) // 3600,
            "s_last_type": kind[ends],
        }
    )
    return out.astype({c: np.float32 for c in out.columns if c != "session"})
