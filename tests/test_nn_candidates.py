import numpy as np
import torch

from otto.candidates import nn
from otto.models import nn_data, nn_model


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


def test_shape_range_order_and_no_duplicates():
    model, index = tiny_model()
    out = nn.candidates(events(), model, index, n=10)
    assert len(out) == 60 and (out.groupby("session").size() == 10).all()
    assert not out.duplicated(["session", "aid"]).any()
    assert out["aid"].between(0, 48).all()
    assert out.groupby("session")["score"].apply(lambda s: s.is_monotonic_decreasing).all()


def test_best_candidate_is_the_most_similar_aid():
    model, index = tiny_model()
    ev = events()
    out = nn.candidates(ev, model, index, n=5)
    inputs = nn_data.session_inputs(ev)
    with torch.no_grad():
        tensors = nn_model.batch_tensors(inputs, np.arange(len(inputs["session"])), index.device)
        scores = model.session_vectors(*tensors) @ model.item_vectors(torch.arange(1, 50)).T
    best = scores.argmax(dim=1).numpy()
    first = out.groupby("session").head(1)
    assert first["aid"].to_numpy().tolist() == best.tolist()


def test_result_does_not_depend_on_batch_size_or_other_sessions():
    model, index = tiny_model()
    ev = events()
    small = nn.candidates(ev, model, index, n=8, batch=1)
    large = nn.candidates(ev, model, index, n=8, batch=64)
    assert small["aid"].tolist() == large["aid"].tolist()
    one = {key: values[ev["session"] == 3] for key, values in ev.items()}
    alone = nn.candidates(one, model, index, n=8)
    assert alone["aid"].tolist() == large[large["session"] == 3]["aid"].tolist()
