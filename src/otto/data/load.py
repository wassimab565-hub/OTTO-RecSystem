import numpy as np
import pyarrow.parquet as pq

from otto import config

SECONDS_PER_DAY = 86400


def parquet_dir(name):
    return config.INTERIM_DIR / name


def part_files(name):
    files = sorted(parquet_dir(name).glob("part_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet parts for '{name}': run notebook 02 first")
    return files


def read_part(name, index=0, columns=None):
    return pq.read_table(part_files(name)[index], columns=columns).to_pandas()


def iter_parts(name):
    for path in part_files(name):
        table = pq.read_table(path)
        yield {col: table[col].to_numpy() for col in table.column_names}


def session_lengths(session):
    starts = np.flatnonzero(np.diff(session)) + 1
    bounds = np.concatenate(([0], starts, [len(session)]))
    return np.diff(bounds).astype(np.int32)


def add_counts(total, new):
    if len(new) > len(total):
        total = np.pad(total, (0, len(new) - len(total)))
    total[: len(new)] += new
    return total


def add_daily_counts(daily, ts):
    day = ts // SECONDS_PER_DAY
    first_day = int(day.min())
    for offset, count in enumerate(np.bincount(day - first_day)):
        if count:
            daily[first_day + offset] = daily.get(first_day + offset, 0) + int(count)


def dataset_stats(name):
    """Single pass over the parquet parts; sessions never span two parts."""
    type_counts = np.zeros(3, dtype=np.int64)
    item_events = np.zeros(0, dtype=np.int64)
    lengths, daily = [], {}
    ts_min, ts_max = None, None

    for part in iter_parts(name):
        type_counts += np.bincount(part["type"], minlength=3)
        item_events = add_counts(item_events, np.bincount(part["aid"]))
        lengths.append(session_lengths(part["session"]))
        add_daily_counts(daily, part["ts"])
        part_min, part_max = int(part["ts"].min()), int(part["ts"].max())
        ts_min = part_min if ts_min is None else min(ts_min, part_min)
        ts_max = part_max if ts_max is None else max(ts_max, part_max)

    lengths = np.concatenate(lengths)
    return {
        "n_sessions": len(lengths),
        "n_events": int(type_counts.sum()),
        "n_items": int((item_events > 0).sum()),
        "type_counts": type_counts,
        "session_lengths": lengths,
        "item_events": item_events,
        "daily_events": daily,
        "ts_min": ts_min,
        "ts_max": ts_max,
    }
