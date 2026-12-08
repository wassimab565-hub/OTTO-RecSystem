import numpy as np
import pandas as pd

from otto.data import split

COLUMNS = ["sa_clicks", "sa_carts", "sa_orders", "sa_since_last", "sa_age_last", "sa_age_first"]


def session_aid_features(events, pool):
    """How each pool (session, aid) appears in the input events; rows follow the pool order."""
    lengths, starts, session_idx = split.session_layout(events["session"])
    from_end = lengths[session_idx] - 1 - (np.arange(len(session_idx)) - starts[session_idx])
    last_ts = events["ts"][starts + lengths - 1].astype(np.int64)
    kind = events["type"]
    frame = pd.DataFrame(
        {
            "session": events["session"], "aid": events["aid"],
            "sa_clicks": kind == 0, "sa_carts": kind == 1, "sa_orders": kind == 2,
            "from_end": from_end, "age": last_ts[session_idx] - events["ts"],
        }
    )
    grouped = frame.groupby(["session", "aid"], sort=False).agg(
        sa_clicks=("sa_clicks", "sum"), sa_carts=("sa_carts", "sum"), sa_orders=("sa_orders", "sum"),
        sa_since_last=("from_end", "min"), sa_age_last=("age", "min"), sa_age_first=("age", "max"),
    )
    out = pool[["session", "aid"]].merge(grouped.reset_index(), on=["session", "aid"], how="left")
    out = out[COLUMNS].astype(np.float32)
    out[COLUMNS[:3]] = out[COLUMNS[:3]].fillna(0)
    return out
