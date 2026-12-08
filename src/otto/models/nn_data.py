import numpy as np
import pandas as pd

from otto import config
from otto.data import split

N_AIDS = 1_855_603  # OTTO items; token = aid + 1, token 0 is padding
PAD = 0
WINDOW = 20  # last events of a session given to the model
N_POSITIVES = 5  # future aids used as targets
FUTURE_SPAN = 20  # targets are taken among the first events after the cut
CUT_SALT = config.SEED + 100  # independent from the validation cut and from the sampling


def window_arrays(events, starts, ends, window=WINDOW):
    """Last `window` events before each end index, right-aligned, padded on the left."""
    index = ends[:, None] - window + np.arange(window)[None, :]
    valid = index >= starts[:, None]
    index = np.where(valid, index, 0)
    tokens = np.where(valid, events["aid"][index] + 1, PAD).astype(np.int32)
    types = np.where(valid, events["type"][index], 0).astype(np.int8)
    ts = np.where(valid, events["ts"][index], 0).astype(np.int32)
    return tokens, types, ts


def session_inputs(events, window=WINDOW):
    """Model input of whole sessions (validation input or test.jsonl)."""
    lengths, starts, _ = split.session_layout(events["session"])
    tokens, types, ts = window_arrays(events, starts, starts + lengths, window)
    return {"session": events["session"][starts], "tokens": tokens, "types": types, "ts": ts}


def future_positives(events, session_idx, starts, cut, n_sessions, n_positives=N_POSITIVES):
    """First distinct aids after the cut of each session (token = aid + 1, PAD when fewer)."""
    after = np.arange(len(session_idx)) - starts[session_idx] - cut[session_idx]
    keep = (after >= 0) & (after < FUTURE_SPAN)
    frame = pd.DataFrame({"s": session_idx[keep], "aid": events["aid"][keep]})
    frame = frame.drop_duplicates(["s", "aid"])
    slot = frame.groupby("s", sort=False).cumcount().to_numpy()
    frame, slot = frame[slot < n_positives], slot[slot < n_positives]
    positives = np.full((n_sessions, n_positives), PAD, dtype=np.int32)
    positives[frame["s"].to_numpy(), slot] = frame["aid"].to_numpy() + 1
    return positives


def build_pairs(part, window=WINDOW, n_positives=N_POSITIVES, salt=CUT_SALT):
    """Cut each session at a random k in [1, n-1]: input = first k events, positives = later aids."""
    lengths, starts, session_idx = split.session_layout(part["session"])
    uniform = split.hash_uniform(part["session"][starts], salt)
    cut = np.minimum(1 + (uniform * (lengths - 1)).astype(np.int64), lengths - 1)
    tokens, types, ts = window_arrays(part, starts, starts + cut, window)
    positives = future_positives(part, session_idx, starts, cut, len(lengths), n_positives)
    return {"session": part["session"][starts], "tokens": tokens, "types": types, "ts": ts,
            "positives": positives}


def training_set(fraction=0.1, **kwargs):
    """Pairs of a deterministic share of the train-period sessions (validation week excluded)."""
    parts = [build_pairs(part, **kwargs) for part in split.iter_split("train_period", fraction)]
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def time_features(tokens, ts):
    """(n, window, 3): sin and cos of the hour of day, log1p of the gap to the previous event; 0 on padding."""
    valid = tokens > PAD
    angle = (ts % 86400) / 86400.0 * 2 * np.pi
    gap = np.zeros(ts.shape, dtype=np.float64)
    both = valid[:, 1:] & valid[:, :-1]
    gap[:, 1:] = np.where(both, ts[:, 1:].astype(np.int64) - ts[:, :-1], 0)
    features = np.stack([np.sin(angle), np.cos(angle), np.log1p(np.maximum(gap, 0))], axis=-1)
    return (features * valid[..., None]).astype(np.float32)
