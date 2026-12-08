import numpy as np
import pandas as pd

from otto.candidates import baselines
from otto.data import submission
from otto.evaluation import ranker_eval
from otto.features import aid
from otto.models import inference

END = 30 * 86400
POPULAR = np.arange(100, 160, dtype=np.int32)


def events(n_sessions=30):
    rows = [(s, (s + i) % 7, END - 1000 + 10 * i, i % 3) for s in range(n_sessions) for i in range(2 + s % 4)]
    s, a, ts, kind = (np.array(col) for col in zip(*rows))
    return {"session": s.astype(np.int32), "aid": a.astype(np.int32), "ts": ts.astype(np.int32), "type": kind.astype(np.int8)}


def toy_generate(chunk):
    seen = baselines.last_aids(chunk, 20)
    seen["pool_rank"] = seen.groupby("session", sort=False).cumcount().astype(np.int16)
    return seen


def run(chunk_sessions):
    data = events()
    table = aid.aid_table(aid.aid_counts([data], END), n_aids=10)
    cosine = lambda ev, pool: np.zeros(len(pool), dtype=np.float32)
    parts = [{key: values[data["session"] < 15] for key, values in data.items()},
             {key: values[data["session"] >= 15] for key, values in data.items()}]
    return list(inference.predict_chunks(parts, toy_generate, table, cosine, ranker_eval.pool_scorer, POPULAR, chunk_sessions))


def test_every_session_and_type_gets_exactly_20_aids_whatever_the_chunking():
    for chunk_sessions in (4, 1000):
        chunks = run(chunk_sessions)
        out = pd.concat(chunks, ignore_index=True)
        sizes = out.groupby(["session", "type"]).size()
        assert len(sizes) == 30 * 3 and (sizes == 20).all()
        assert not out.duplicated(["session", "type", "aid"]).any()
        assert len(submission.format_lines(out)) == 90


def test_predictions_do_not_depend_on_the_chunking():
    a = pd.concat(run(4), ignore_index=True).sort_values(["session", "type"], kind="stable")
    b = pd.concat(run(1000), ignore_index=True).sort_values(["session", "type"], kind="stable")
    assert a["aid"].tolist() == b["aid"].tolist()
