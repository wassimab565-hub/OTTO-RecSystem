import numpy as np
import pandas as pd
import torch

from otto.models import nn_data, nn_model

SESSION_BATCH = 256  # sessions scored against all aids at once (256 x 1.86M scores in fp16 = 1 GB)


@torch.no_grad()
def build_index(model, dtype=torch.float16):
    """Unit vectors of all aids (row i is aid i), kept on the model's device."""
    device = next(model.parameters()).device
    tokens = torch.arange(1, model.items.num_embeddings, device=device)
    return model.item_vectors(tokens).to(dtype)


@torch.no_grad()
def candidates(events, model, index, n, batch=SESSION_BATCH):
    """Top-n aids by cosine similarity to the session vector, best first (session, aid, score)."""
    model.eval()
    inputs = nn_data.session_inputs(events)
    frames = []
    for first in range(0, len(inputs["session"]), batch):
        rows = np.arange(first, min(first + batch, len(inputs["session"])))
        tensors = nn_model.batch_tensors(inputs, rows, index.device)
        sessions = model.session_vectors(*tensors).to(index.dtype)
        scores, aids = (sessions @ index.T).topk(n, dim=1)
        frames.append(
            pd.DataFrame(
                {
                    "session": np.repeat(inputs["session"][rows], n),
                    "aid": aids.cpu().numpy().ravel().astype(np.int32),
                    "score": scores.float().cpu().numpy().ravel(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
