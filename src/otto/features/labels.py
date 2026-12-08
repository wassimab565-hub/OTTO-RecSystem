import numpy as np
import pandas as pd

from otto import config
from otto.data import split
from otto.evaluation import candidate_recall, metrics

KINDS = tuple(metrics.TYPE_IDS)
Y_COLUMNS = [f"y_{kind}" for kind in KINDS]
HAS_COLUMNS = [f"has_{kind}" for kind in KINDS]
NEGATIVE_RATES = {"clicks": 0.05, "carts": 0.25, "orders": 0.40}  # starting values (1st place)
NEGATIVE_SALT = config.SEED + 300  # independent from the other hash salts
KEY_BITS = 21  # aids are below 2**21


def add_labels(pool, labels):
    """Per pool row and type: y_<type> (aid is a label of the session) and has_<type> (session has a label)."""
    keys = candidate_recall.keys(pool["session"].to_numpy(), pool["aid"].to_numpy())
    out = pd.DataFrame(index=pool.index)
    for kind, type_id in metrics.TYPE_IDS.items():
        wanted = labels[labels["type"] == type_id]
        wanted_keys = candidate_recall.keys(wanted["session"].to_numpy(), wanted["aid"].to_numpy())
        out[f"y_{kind}"] = np.isin(keys, wanted_keys).astype(np.int8)
        out[f"has_{kind}"] = pool["session"].isin(wanted["session"]).to_numpy()
    return out


def training_rows(frame, kind, rate):
    """Rows that train `kind`: sessions with a label of that type, every positive, negatives kept with probability rate."""
    key = (frame["session"].to_numpy().astype(np.int64) << KEY_BITS) | frame["aid"].to_numpy().astype(np.int64)
    uniform = split.hash_uniform(key, NEGATIVE_SALT + metrics.TYPE_IDS[kind])
    positive = frame[f"y_{kind}"].to_numpy() == 1
    return frame[f"has_{kind}"].to_numpy() & (positive | (uniform < rate))
