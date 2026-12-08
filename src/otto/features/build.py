import numpy as np
import pandas as pd

from otto.features import aid, session, session_aid


def pool_features(pool):
    """Pool columns as features: ranks as they are, scores divided by the best score of the session."""
    out = pd.DataFrame(index=pool.index)
    for column in pool.columns.drop(["session", "aid"]):
        values = pool[column].astype(np.float32)
        if column.endswith("_score"):
            values = values / pool.groupby("session", sort=False)[column].transform("max")
            column = column.replace("_score", "_score_ratio")
        out[column] = values
    return out.astype(np.float32)


def build(events, pool, table, cosine):
    """Features of every (session, aid) pool row, same row order as the pool.

    events: the input events of the pool sessions; table: aid.aid_table of the history;
    cosine: callable (events, pool) -> NN cosine per pool row.
    """
    pool = pool.reset_index(drop=True)
    sessions = session.session_features(events)
    rows = pd.Index(sessions["session"]).get_indexer(pool["session"])
    if (rows < 0).any():
        raise ValueError("pool sessions must come from events")
    by_session = sessions.drop(columns="session").iloc[rows].reset_index(drop=True)
    parts = [
        pool[["session", "aid"]],
        pool_features(pool),
        session_aid.session_aid_features(events, pool),
        aid.aid_features(pool, table),
        by_session,
    ]
    out = pd.concat(parts, axis=1)
    out["nn_cosine"] = np.asarray(cosine(events, pool), dtype=np.float32)
    return out
