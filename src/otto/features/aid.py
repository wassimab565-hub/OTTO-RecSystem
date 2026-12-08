import numpy as np
import pandas as pd

from otto.data import load
from otto.models import nn_data

WINDOWS = (1, 7)  # days before the end of the history
N_TYPES = 3
COLUMNS = ["a_pct_all", "a_pct_1d", "a_pct_7d", "a_pct_carts", "a_pct_orders",
           "a_cart_share", "a_order_share", "a_trend_7d"]


def aid_counts(parts, end_ts, windows=WINDOWS):
    """Event counts per type and aid over the whole history and over its last `windows` days."""
    since = {w: end_ts - w * load.SECONDS_PER_DAY for w in windows}
    counts = {name: [np.zeros(0, dtype=np.int64) for _ in range(N_TYPES)] for name in ("all", *windows)}
    for part in parts:
        for kind in range(N_TYPES):
            of_type = part["type"] == kind
            counts["all"][kind] = load.add_counts(counts["all"][kind], np.bincount(part["aid"][of_type]))
            for w in windows:
                recent = of_type & (part["ts"] >= since[w])
                counts[w][kind] = load.add_counts(counts[w][kind], np.bincount(part["aid"][recent]))
    return counts


def total(counts, n_aids):
    result = np.zeros(n_aids, dtype=np.int64)
    for per_type in counts:
        result[: len(per_type)] += per_type
    return result


def percentile(values):
    return pd.Series(values).rank(pct=True).to_numpy()


def share(values):
    return values / values.sum()


def aid_table(counts, n_aids=nn_data.N_AIDS):
    """Per-aid features (row i = aid i): popularity percentiles, type shares and a recent trend.

    Percentiles and shares are normalised, so they stay comparable when the history length changes.
    """
    everything = total(counts["all"], n_aids)
    last_week = total(counts[7], n_aids)
    carts = np.zeros(n_aids, dtype=np.int64)
    orders = np.zeros(n_aids, dtype=np.int64)
    carts[: len(counts["all"][1])] = counts["all"][1]
    orders[: len(counts["all"][2])] = counts["all"][2]
    seen = everything > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        table = pd.DataFrame(
            {
                "a_pct_all": percentile(everything),
                "a_pct_1d": percentile(total(counts[1], n_aids)),
                "a_pct_7d": percentile(last_week),
                "a_pct_carts": percentile(carts),
                "a_pct_orders": percentile(orders),
                "a_cart_share": np.where(seen, carts / everything, np.nan),
                "a_order_share": np.where(seen, orders / everything, np.nan),
                "a_trend_7d": np.where(seen, share(last_week) / share(everything), np.nan),
            }
        )
    return table.astype(np.float32)


def aid_features(pool, table):
    """Table rows of the pool aids, in the pool order."""
    values = table.to_numpy()[pool["aid"].to_numpy()]
    return pd.DataFrame(values, columns=table.columns)
