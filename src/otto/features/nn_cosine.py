import numpy as np
import pandas as pd
import torch

from otto.models import nn_data, nn_model

SESSION_BATCH = 4096
ROW_BATCH = 1_000_000


@torch.no_grad()
def cosine(events, pool, model, index, batch=SESSION_BATCH, rows=ROW_BATCH):
    """Cosine between the session vector and the aid vector of every pool row (pool order)."""
    model.eval()
    inputs = nn_data.session_inputs(events)
    n_sessions = len(inputs["session"])
    vectors = torch.cat(
        [
            model.session_vectors(
                *nn_model.batch_tensors(inputs, np.arange(first, min(first + batch, n_sessions)), index.device)
            ).float()
            for first in range(0, n_sessions, batch)
        ]
    )
    session_row = pd.Index(inputs["session"]).get_indexer(pool["session"].to_numpy())
    if (session_row < 0).any():
        raise ValueError("pool sessions must come from events")
    aids = pool["aid"].to_numpy().copy()
    out = np.empty(len(pool), dtype=np.float32)
    for first in range(0, len(pool), rows):
        part = slice(first, first + rows)
        row = torch.from_numpy(session_row[part]).long().to(index.device)
        aid = torch.from_numpy(aids[part]).long().to(index.device)
        out[part] = (vectors[row] * index[aid].float()).sum(dim=-1).cpu().numpy()
    return out
