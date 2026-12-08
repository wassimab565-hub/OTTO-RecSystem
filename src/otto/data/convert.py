import json
import shutil
from array import array
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from otto import config
from otto.data.load import parquet_dir

TYPE_TO_ID = {"clicks": 0, "carts": 1, "orders": 2}
CHUNK_SESSIONS = 1_000_000
SCHEMA = pa.schema(
    [("session", pa.int32()), ("aid", pa.int32()), ("ts", pa.int32()), ("type", pa.int8())]
)


def parse_chunk(lines):
    """Parse jsonl lines into a flat events table (ts in seconds, order preserved)."""
    session, aid, ts, kind = array("i"), array("i"), array("i"), array("b")
    n_sessions = 0
    for line in lines:
        obj = json.loads(line)
        events = obj["events"]
        session.extend([obj["session"]] * len(events))
        aid.extend([e["aid"] for e in events])
        ts.extend([e["ts"] // 1000 for e in events])
        kind.extend([TYPE_TO_ID[e["type"]] for e in events])
        n_sessions += 1
    if n_sessions == 0:
        return None, 0
    columns = [
        pa.array(np.frombuffer(session, dtype=np.int32)),
        pa.array(np.frombuffer(aid, dtype=np.int32)),
        pa.array(np.frombuffer(ts, dtype=np.int32)),
        pa.array(np.frombuffer(kind, dtype=np.int8)),
    ]
    return pa.Table.from_arrays(columns, schema=SCHEMA), n_sessions


def convert_file(src, dst):
    dst = Path(dst)
    if dst.exists():
        print(f"{dst.name}: already converted, skipped")
        return
    tmp = dst.with_name(dst.name + "_tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    n_sessions = n_events = part = 0
    with open(src, "r", encoding="utf-8") as f:
        while True:
            table, chunk_sessions = parse_chunk(islice(f, CHUNK_SESSIONS))
            if table is None:
                break
            pq.write_table(table, tmp / f"part_{part:04d}.parquet", compression="zstd")
            n_sessions += chunk_sessions
            n_events += table.num_rows
            part += 1
            print(f"{dst.name} part {part}: {n_sessions:,} sessions, {n_events:,} events")
    tmp.rename(dst)


def convert_all():
    for name in ("test", "train"):
        convert_file(config.RAW_DIR / f"{name}.jsonl", parquet_dir(name))
