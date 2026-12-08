import numpy as np
import pandas as pd

from otto import config
from otto.data import load, split

SKIP = ("session", "aid", "label")
GROUPS = {"period": ("period_",), "type": ("type_",), "nn": ("nn_cosine",)}  # ablation groups
FAMILIES = (("nn_cosine", "nn"), ("sa_", "session x aid"), ("a_", "aid"), ("s_", "session"),
            ("period_", "covisit period"), ("type_", "covisit type"), ("visited_", "visited"),
            ("popular_", "popular"), ("pool_", "pool"))


def family(column):
    for prefix, name in FAMILIES:
        if column.startswith(prefix):
            return name
    return "other"


def feature_columns(frame, drop_prefixes=()):
    """Feature columns of a features table, in file order, without the keys, labels and dropped groups."""
    columns = [c for c in frame.columns if c not in SKIP and not c.startswith(("y_", "has_"))]
    return [c for c in columns if not c.startswith(tuple(drop_prefixes))]


def load_train(kind):
    files = sorted((config.FEATURES_DIR / f"train_{kind}").glob("part_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no features for train_{kind}: run notebook 06 first")
    return pd.concat((pd.read_parquet(path) for path in files), ignore_index=True)


def group_sizes(session):
    """Rows per session; raises if the rows of a session are not contiguous."""
    sizes = load.session_lengths(session)
    if len(sizes) != len(np.unique(session)):
        raise ValueError("rows of a session must be contiguous")
    return sizes


def internal_mask(session, share=config.RANKER_INTERNAL_SHARE):
    """Sessions of the internal validation set (early stopping): u < share."""
    return split.hash_uniform(session, config.RANKER_INTERNAL_SALT) < share


def train_mask(session, share=config.RANKER_INTERNAL_SHARE, fraction=None):
    """Sessions used to fit: all the others, or (benchmark) the next `fraction` of the uniform range."""
    uniform = split.hash_uniform(session, config.RANKER_INTERNAL_SALT)
    upper = 1.0 if fraction is None else share + fraction
    return (uniform >= share) & (uniform < upper)


def subset(frame, mask, columns):
    part = frame.loc[mask]
    session = part["session"].to_numpy()
    return {"X": part[columns], "y": part["label"].to_numpy(), "session": session, "sizes": group_sizes(session)}


def make_sets(frame, drop_prefixes=(), fraction=None):
    """Fit and internal validation sets of one type; the internal set never overlaps the fit set."""
    columns = feature_columns(frame, drop_prefixes)
    session = frame["session"].to_numpy()
    return {
        "columns": columns,
        "train": subset(frame, train_mask(session, fraction=fraction), columns),
        "val": subset(frame, internal_mask(session), columns),
    }
