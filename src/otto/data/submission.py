from pathlib import Path

import pandas as pd

from otto.evaluation import metrics

K = metrics.K
TYPE_NAMES = list(metrics.TYPE_IDS)


def format_lines(predictions):
    """Rows 'session_type,aid aid ...' for a chunk with exactly K predictions per session and type."""
    predictions = predictions.sort_values(["session", "type"], kind="stable")
    sizes = predictions.groupby(["session", "type"], sort=False).size()
    if (sizes != K).any():
        raise ValueError(f"every (session, type) needs exactly {K} predictions")
    sessions = predictions["session"].to_numpy()[::K].tolist()
    types = predictions["type"].to_numpy()[::K].tolist()
    aids = predictions["aid"].to_numpy().reshape(-1, K).tolist()
    return [
        f"{session}_{TYPE_NAMES[kind]},{' '.join(map(str, row))}"
        for session, kind, row in zip(sessions, types, aids)
    ]


def write_submission(chunks, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = 0
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("session_type,labels\n")
        for predictions in chunks:
            lines = format_lines(predictions)
            f.write("\n".join(lines) + "\n")
            n_rows += len(lines)
    print(f"{path.name}: {n_rows:,} rows")


def check_submission(path, sample_path):
    """Header, at most K integer aids per row, and the same rows as sample_submission.csv."""
    keys = []
    with open(path, "r", encoding="utf-8") as f:
        if f.readline().strip() != "session_type,labels":
            raise ValueError("wrong header")
        for line in f:
            key, labels = line.rstrip("\n").split(",")
            aids = labels.split()
            if len(aids) > K or not all(aid.isdigit() for aid in aids):
                raise ValueError(f"bad row {key}")
            keys.append(key)
    expected = pd.read_csv(sample_path, usecols=["session_type"])["session_type"]
    if len(keys) != len(expected) or set(keys) != set(expected):
        raise ValueError("rows differ from sample_submission.csv")
    print(f"submission OK: {len(keys):,} rows")
