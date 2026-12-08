import shutil

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from otto import config
from otto.data import load
from otto.data.convert import SCHEMA

MIN_EVENTS = 2
LABELS_SCHEMA = pa.schema([("session", pa.int32()), ("type", pa.int8()), ("aid", pa.int32())])
SPLIT_NAMES = ("train_period", "val_input", "val_labels")


def hash_uniform(session, salt):
    """Deterministic uniform [0, 1) value per session id (SplitMix64); independent of chunking."""
    mixed = np.uint64((salt * 0x9E3779B97F4A7C15) % 2**64)
    with np.errstate(over="ignore"):
        x = session.astype(np.uint64) + mixed
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) / 2**53


def sample_mask(session, fraction, seed=config.SEED):
    return hash_uniform(session, seed + 1) < fraction


RANKER_ROLES = ("train", "eval", "eval_dev", "eval_final")


def ranker_mask(session, role, scale=1.0):
    """Validation sessions of the ranker, disjoint: 'train' (u < train share), 'eval' (next eval share),
    split in two halves 'eval_dev' (decisions, ablation) and 'eval_final' (final score only).

    scale in (0, 1] keeps the first part of each share (nested subsets, for fast iteration).
    """
    if role not in RANKER_ROLES:
        raise ValueError(f"role must be one of {RANKER_ROLES}")
    if not 0 < scale <= 1:
        raise ValueError("scale must be in (0, 1]")
    uniform = hash_uniform(session, config.RANKER_SALT)
    train, evaluation = config.RANKER_TRAIN_SHARE, config.RANKER_EVAL_SHARE
    if role == "train":
        return uniform < train * scale
    if role == "eval":
        return (uniform >= train) & (uniform < train + evaluation * scale)
    half = evaluation / 2
    start = train if role == "eval_dev" else train + half
    return (uniform >= start) & (uniform < start + half * scale)


def find_split_ts(name="train"):
    ts_max = max(
        int(pq.read_table(path, columns=["ts"])["ts"].to_numpy().max())
        for path in load.part_files(name)
    )
    return ts_max - config.VAL_DAYS * load.SECONDS_PER_DAY


def session_layout(session):
    lengths = load.session_lengths(session)
    starts = np.cumsum(lengths) - lengths
    session_idx = np.repeat(np.arange(len(lengths)), lengths)
    return lengths, starts, session_idx


def at_least_min_events(session_idx, keep, n_sessions):
    counts = np.bincount(session_idx[keep], minlength=n_sessions)
    return (counts >= MIN_EVENTS)[session_idx]


def select(events, mask):
    return {col: values[mask] for col, values in events.items()}


def train_part(part, split_ts):
    """Sessions starting at or before split_ts, trimmed to ts < split_ts, with 2+ events left."""
    lengths, starts, session_idx = session_layout(part["session"])
    first_ts = part["ts"][starts]
    keep = (first_ts[session_idx] <= split_ts) & (part["ts"] < split_ts)
    keep &= at_least_min_events(session_idx, keep, len(lengths))
    return select(part, keep)


def mark_aids(known, aids):
    top = int(aids.max()) + 1
    if top > len(known):
        known = np.pad(known, (0, top - len(known)))
    known[aids] = True
    return known


def is_known(known, aids):
    inside = aids < len(known)
    result = np.zeros(len(aids), dtype=bool)
    result[inside] = known[aids[inside]]
    return result


def empty_labels():
    return pd.DataFrame({"session": np.zeros(0, np.int32), "type": np.zeros(0, np.int8),
                         "aid": np.zeros(0, np.int32)})


def split_at_cut(events, cut):
    """Input = first cut[i] events of session i; labels = next click, carts and orders after it."""
    lengths, starts, session_idx = session_layout(events["session"])
    position = np.arange(len(session_idx)) - starts[session_idx]
    is_input = position < cut[session_idx]
    after = pd.DataFrame({col: values[~is_input] for col, values in events.items()})
    clicks = after[after["type"] == 0].drop_duplicates("session")
    others = after[after["type"] > 0].drop_duplicates(["session", "type", "aid"])
    labels = pd.concat([clicks, others])[["session", "type", "aid"]]
    return select(events, is_input), labels.reset_index(drop=True)


def cut_sessions(events, seed=config.SEED):
    """Random cut k in [1, n-1] per session (as the official testset.py)."""
    lengths, starts, _ = session_layout(events["session"])
    uniform = hash_uniform(events["session"][starts], seed)
    cut = 1 + (uniform * (lengths - 1)).astype(np.int64)
    return split_at_cut(events, np.minimum(cut, lengths - 1))


def val_part(part, split_ts, known_aids, seed=config.SEED):
    """Sessions starting after split_ts, unknown aids removed, 2+ events left, then cut."""
    lengths, starts, session_idx = session_layout(part["session"])
    first_ts = part["ts"][starts]
    keep = (first_ts[session_idx] > split_ts) & is_known(known_aids, part["aid"])
    keep &= at_least_min_events(session_idx, keep, len(lengths))
    if not keep.any():
        return select(part, keep), empty_labels()
    return cut_sessions(select(part, keep), seed)


def write_events(events, directory, index):
    table = pa.Table.from_pydict(events, schema=SCHEMA)
    pq.write_table(table, directory / f"part_{index:04d}.parquet", compression="zstd")


def write_labels(labels, directory, index):
    table = pa.Table.from_pandas(labels, schema=LABELS_SCHEMA, preserve_index=False)
    pq.write_table(table, directory / f"part_{index:04d}.parquet", compression="zstd")


def build_split():
    """Two passes over the train parquet parts; writes train_period, val_input and val_labels."""
    out = config.SPLIT_DIR
    if out.exists():
        print(f"{out.name}: already built, delete data/processed/split to redo")
        return
    tmp = out.with_name(out.name + "_tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    dirs = {name: tmp / name for name in SPLIT_NAMES}
    for directory in dirs.values():
        directory.mkdir(parents=True)

    split_ts = find_split_ts()
    known = np.zeros(0, dtype=bool)
    counts = dict.fromkeys(("train_events", "val_sessions", "val_input_events", "val_labels"), 0)

    for index, part in enumerate(load.iter_parts("train")):
        events = train_part(part, split_ts)
        if len(events["session"]):
            known = mark_aids(known, events["aid"])
            write_events(events, dirs["train_period"], index)
            counts["train_events"] += len(events["session"])
        print(f"pass 1 part {index + 1}: {counts['train_events']:,} train-period events")

    for index, part in enumerate(load.iter_parts("train")):
        inputs, labels = val_part(part, split_ts, known)
        if len(inputs["session"]):
            write_events(inputs, dirs["val_input"], index)
            write_labels(labels, dirs["val_labels"], index)
            counts["val_sessions"] += len(load.session_lengths(inputs["session"]))
            counts["val_input_events"] += len(inputs["session"])
            counts["val_labels"] += len(labels)
        print(f"pass 2 part {index + 1}: {counts['val_sessions']:,} validation sessions")

    tmp.rename(out)
    return {"split_ts": split_ts, **counts}


def iter_split(name, fraction=None, role=None, scale=1.0):
    """Yield the parts of a split table; fraction keeps a deterministic share of sessions,
    role ('train' / 'eval' / 'eval_dev' / 'eval_final') keeps the ranker sessions of the validation tables."""
    for path in sorted((config.SPLIT_DIR / name).glob("part_*.parquet")):
        table = pq.read_table(path)
        part = {col: table[col].to_numpy() for col in table.column_names}
        if fraction is not None:
            part = select(part, sample_mask(part["session"], fraction))
        if role is not None:
            part = select(part, ranker_mask(part["session"], role, scale))
        yield part