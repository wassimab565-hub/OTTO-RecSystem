import numpy as np
import pandas as pd
import torch

from otto.candidates import nn
from otto.features import nn_cosine
from otto.models import nn_model


def events(n_sessions=6, seed=0):
    rng = np.random.default_rng(seed)
    rows = [(s, int(rng.integers(0, 40)), 1000 + 60 * i, int(rng.integers(0, 3)))
            for s in range(n_sessions) for i in range(int(rng.integers(2, 6)))]
    session, aid, ts, kind = (np.array(col) for col in zip(*rows))
    return {"session": session.astype(np.int32), "aid": aid.astype(np.int32),
            "ts": ts.astype(np.int32), "type": kind.astype(np.int8)}


def tiny_model():
    torch.manual_seed(0)
    model = nn_model.SessionModel(n_tokens=50).eval()
    return model, nn.build_index(model, dtype=torch.float32)


def test_cosine_matches_the_scores_of_the_nn_candidates():
    model, index = tiny_model()
    ev = events()
    top = nn.candidates(ev, model, index, n=6)
    out = nn_cosine.cosine(ev, top[["session", "aid"]], model, index)
    assert np.allclose(out, top["score"].to_numpy(), atol=1e-5)


def test_leakage_cosine_depends_only_on_the_own_input_events():
    model, index = tiny_model()
    ev = events()
    pool = pd.DataFrame({"session": np.repeat(np.arange(6, dtype=np.int32), 3),
                         "aid": np.tile(np.array([1, 7, 30], dtype=np.int32), 6)})
    full = nn_cosine.cosine(ev, pool, model, index)
    small = nn_cosine.cosine(ev, pool, model, index, batch=1, rows=5)
    assert np.allclose(full, small, atol=1e-6)
    one = {key: values[ev["session"] == 3] for key, values in ev.items()}
    alone = nn_cosine.cosine(one, pool[pool["session"] == 3].reset_index(drop=True), model, index)
    assert np.allclose(alone, full[pool["session"].to_numpy() == 3], atol=1e-6)
