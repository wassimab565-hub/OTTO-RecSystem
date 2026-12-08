from collections import Counter

import numpy as np
import pandas as pd

from otto import config
from otto.data import split
from otto.evaluation import validation
from otto.features import labels
from otto.features.build import build as build_features


def iter_chunks(role, scale, chunk_sessions):
    """(input events, labels) of the ranker sessions of a role, in chunks of whole sessions."""
    inputs_parts = split.iter_split("val_input", role=role, scale=scale)
    labels_parts = split.iter_split("val_labels", role=role, scale=scale)
    for inputs, part_labels in zip(inputs_parts, labels_parts):
        part_labels = pd.DataFrame(part_labels)
        for chunk in validation.iter_chunks(inputs, chunk_sessions):
            if len(chunk["session"]):
                yield chunk, part_labels[part_labels["session"].isin(np.unique(chunk["session"]))]


def build_chunk(events, chunk_labels, generate, table, cosine):
    """Features and labels of every pool row of the chunk (generate: events -> pool with source columns)."""
    frame = build_features(events, generate(events), table, cosine)
    return pd.concat([frame, labels.add_labels(frame, chunk_labels)], axis=1)


def save(frame, name, index):
    directory = config.FEATURES_DIR / name
    directory.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(directory / f"part_{index:04d}.parquet", compression="zstd", index=False)


def write_part(frame, role, index, rates=labels.NEGATIVE_RATES):
    """eval: all rows, labels of the three types. train: per type the sampled rows with one `label` column."""
    if role == "eval":
        save(frame.drop(columns=labels.HAS_COLUMNS), "eval", index)
        return {"eval": {"rows": len(frame), **{y: int(frame[y].sum()) for y in labels.Y_COLUMNS}}}
    stats = {}
    for kind, rate in rates.items():
        rows = labels.training_rows(frame, kind, rate)
        part = frame.loc[rows].drop(columns=labels.Y_COLUMNS + labels.HAS_COLUMNS)
        part["label"] = frame.loc[rows, f"y_{kind}"].to_numpy()
        save(part, f"train_{kind}", index)
        stats[f"train_{kind}"] = {"rows": len(part), "positives": int(part["label"].sum())}
    return stats


def build(role, scale, generate, table, cosine, chunk_sessions=20_000, rates=labels.NEGATIVE_RATES):
    """Write the features of a ranker role to config.FEATURES_DIR; returns row counts per output."""
    if role not in ("train", "eval"):
        raise ValueError("role must be 'train' or 'eval'")
    names = ["eval"] if role == "eval" else [f"train_{kind}" for kind in rates]
    if any((config.FEATURES_DIR / name).exists() for name in names):
        raise FileExistsError(f"delete {[n for n in names]} in data/processed/features to redo")
    totals = {name: Counter() for name in names}
    for index, (events, chunk_labels) in enumerate(iter_chunks(role, scale, chunk_sessions)):
        frame = build_chunk(events, chunk_labels, generate, table, cosine)
        for name, values in write_part(frame, role, index, rates).items():
            totals[name].update(values)
        print(f"{role} chunk {index + 1}: {len(frame):,} rows")
    return {name: dict(counter) for name, counter in totals.items()}
