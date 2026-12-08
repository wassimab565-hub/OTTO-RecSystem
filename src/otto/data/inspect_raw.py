import json
from collections import Counter
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path


def read_sessions(path, n_sessions=5):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in islice(f, n_sessions)]


def format_ts(ts_ms):
    return datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def inspect_raw(path, n_sessions=5):
    path = Path(path)
    sessions = read_sessions(path, n_sessions)
    first_event = sessions[0]["events"][0]

    print(f"File: {path.name}")
    print(f"Session keys: {sorted(sessions[0])}")
    print(f"Event keys and value types: { {k: type(v).__name__ for k, v in first_event.items()} }")
    print(f"Example event: {first_event}")
    print(f"ts {first_event['ts']} read as milliseconds = {format_ts(first_event['ts'])}\n")

    type_counts = Counter()
    for session in sessions:
        events = session["events"]
        ts = [e["ts"] for e in events]
        type_counts.update(e["type"] for e in events)
        print(
            f"session={session['session']} n_events={len(events)} "
            f"ts_sorted={ts == sorted(ts)} first={format_ts(ts[0])} last={format_ts(ts[-1])}"
        )
    print(f"\nEvent types in the sample: {dict(type_counts)}")
