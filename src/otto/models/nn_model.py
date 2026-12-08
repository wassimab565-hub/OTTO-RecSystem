import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from otto import config
from otto.models import nn_data

DIM = 64  # embedding size of aids and sessions
HIDDEN = 256
TYPE_DIM = 8
TEMPERATURE = 0.05
N_NEGATIVES = 4096  # random aids added to the in-batch positives
BATCH = 2048
LR = 1e-3


class SessionModel(nn.Module):
    """Aid embeddings shared by input and targets; an MLP turns the last events into a session vector."""

    def __init__(self, n_tokens=nn_data.N_AIDS + 1, dim=DIM, hidden=HIDDEN, window=nn_data.WINDOW):
        super().__init__()
        self.items = nn.Embedding(n_tokens, dim, padding_idx=nn_data.PAD)
        self.types = nn.Embedding(3, TYPE_DIM)
        self.mlp = nn.Sequential(
            nn.Linear(window * (dim + TYPE_DIM + 3), hidden), nn.ReLU(), nn.Linear(hidden, dim)
        )

    def item_vectors(self, tokens):
        return F.normalize(self.items(tokens), dim=-1)

    def session_vectors(self, tokens, types, time):
        x = torch.cat([self.items(tokens), self.types(types), time], dim=-1)
        x = x * (tokens > nn_data.PAD).unsqueeze(-1)
        return F.normalize(self.mlp(x.flatten(1)), dim=-1)


def contrastive_loss(model, batch, positives, n_negatives=N_NEGATIVES, temperature=TEMPERATURE):
    """Cross-entropy of the cosine scores: candidates = one positive per session + random negatives."""
    session = model.session_vectors(*batch)
    negatives = torch.randint(1, model.items.num_embeddings, (n_negatives,), device=positives.device)
    candidates = torch.cat([positives, negatives])
    logits = session @ model.item_vectors(candidates).T / temperature
    same = candidates[None, :] == positives[:, None]
    rows = torch.arange(len(positives), device=positives.device)
    same[rows, rows] = False  # the true positive stays, any other copy of it is not a negative
    return F.cross_entropy(logits.masked_fill(same, float("-inf")), rows)


def pick_positive(positives, rng):
    """One random valid positive token per session (positives: numpy, PAD where missing)."""
    n_valid = (positives > nn_data.PAD).sum(axis=1)
    slot = (rng.random(len(positives)) * n_valid).astype(np.int64)
    return positives[np.arange(len(positives)), slot]


def batch_tensors(data, index, device):
    tokens, ts = data["tokens"][index], data["ts"][index]
    return (
        torch.from_numpy(tokens).long().to(device),
        torch.from_numpy(data["types"][index]).long().to(device),
        torch.from_numpy(nn_data.time_features(tokens, ts)).to(device),
    )


def train(data, epochs=1, batch_size=BATCH, max_minutes=None, device=None, log_every=200):
    """Train on the pairs of nn_data.training_set; stops after max_minutes if given."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config.SEED)
    rng = np.random.default_rng(config.SEED)
    model = SessionModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    start, step, losses = time.time(), 0, []
    for epoch in range(epochs):
        order = rng.permutation(len(data["tokens"]))
        for first in range(0, len(order) - batch_size + 1, batch_size):
            index = order[first:first + batch_size]
            batch = batch_tensors(data, index, device)
            positives = torch.from_numpy(pick_positive(data["positives"][index], rng)).long().to(device)
            loss = contrastive_loss(model, batch, positives)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            step += 1
            if step % log_every == 0:
                print(f"epoch {epoch + 1} step {step}: loss {np.mean(losses[-log_every:]):.4f}")
            if max_minutes and time.time() - start > max_minutes * 60:
                print(f"stopped after {max_minutes} minutes, {step} steps")
                return model, losses
    return model, losses


def save(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load(path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = SessionModel()
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device).eval()
