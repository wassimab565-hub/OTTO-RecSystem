import numpy as np
import torch

from otto.models import nn_data, nn_model

N_TOKENS, WINDOW = 64, 4


def toy_batch(n=64):
    tokens = torch.zeros(n, WINDOW).long()
    tokens[:, -1] = torch.arange(n) % 30 + 1
    types = torch.zeros(n, WINDOW).long()
    time = torch.zeros(n, WINDOW, 3)
    positives = tokens[:, -1] % 30 + 1  # the next token: easy to learn
    return (tokens, types, time), positives


def small_model():
    torch.manual_seed(0)
    return nn_model.SessionModel(n_tokens=N_TOKENS, window=WINDOW)


def test_session_vectors_are_unit_norm_and_ignore_padding_content():
    model = small_model()
    (tokens, types, time), _ = toy_batch(8)
    vectors = model.session_vectors(tokens, types, time)
    assert torch.allclose(vectors.norm(dim=-1), torch.ones(8), atol=1e-5)
    other_types, other_time = types.clone(), time.clone()
    other_types[:, 0], other_time[:, 0] = 2, 5.0  # padded position
    assert torch.allclose(model.session_vectors(tokens, other_types, other_time), vectors, atol=1e-6)


def test_loss_decreases_on_a_toy_problem():
    model = small_model()
    batch, positives = toy_batch()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = nn_model.contrastive_loss(model, batch, positives, n_negatives=32).item()
    for _ in range(150):
        loss = nn_model.contrastive_loss(model, batch, positives, n_negatives=32)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.5 * first


def test_loss_stays_finite_when_every_positive_is_the_same_aid():
    model = small_model()
    batch, _ = toy_batch(16)
    positives = torch.full((16,), 7).long()
    assert torch.isfinite(nn_model.contrastive_loss(model, batch, positives, n_negatives=16))


def test_pick_positive_returns_a_valid_positive_of_the_same_row():
    positives = np.array([[5, 6, 0, 0, 0], [9, 0, 0, 0, 0], [1, 2, 3, 4, 5]], dtype=np.int32)
    rng = np.random.default_rng(0)
    for _ in range(50):
        picked = nn_model.pick_positive(positives, rng)
        assert all(p in row and p != nn_data.PAD for p, row in zip(picked, positives))
