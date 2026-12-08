import numpy as np
import pandas as pd
import pytest

from otto import config
from otto.data import split
from otto.models import nn_data

SESSIONS = np.arange(200_000, dtype=np.int32)


def test_roles_are_disjoint_and_deterministic():
    train, evaluation = split.ranker_mask(SESSIONS, "train"), split.ranker_mask(SESSIONS, "eval")
    assert not (train & evaluation).any()
    assert (train == split.ranker_mask(SESSIONS, "train")).all()
    chunked = np.concatenate([split.ranker_mask(c, "eval") for c in np.array_split(SESSIONS, 7)])
    assert (chunked == evaluation).all()


def test_shares_match_the_config():
    train, evaluation = split.ranker_mask(SESSIONS, "train"), split.ranker_mask(SESSIONS, "eval")
    assert abs(train.mean() - config.RANKER_TRAIN_SHARE) < 0.005
    assert abs(evaluation.mean() - config.RANKER_EVAL_SHARE) < 0.005


def test_scale_gives_nested_disjoint_subsets():
    train, evaluation = split.ranker_mask(SESSIONS, "train"), split.ranker_mask(SESSIONS, "eval")
    half_train = split.ranker_mask(SESSIONS, "train", 0.5)
    half_eval = split.ranker_mask(SESSIONS, "eval", 0.5)
    assert not (half_train & ~train).any() and not (half_eval & ~evaluation).any()
    assert not (half_train & half_eval).any()
    assert abs(half_train.mean() - 0.5 * config.RANKER_TRAIN_SHARE) < 0.005
    assert abs(half_eval.mean() - 0.5 * config.RANKER_EVAL_SHARE) < 0.005


def test_split_is_independent_of_the_sample_and_of_the_other_hashes():
    sample = split.sample_mask(SESSIONS, 0.1)
    assert abs(split.ranker_mask(SESSIONS, "train")[sample].mean() - config.RANKER_TRAIN_SHARE) < 0.01
    assert abs(split.ranker_mask(SESSIONS, "eval")[sample].mean() - config.RANKER_EVAL_SHARE) < 0.01
    uniform = split.hash_uniform(SESSIONS, config.RANKER_SALT)
    for salt in (config.SEED, config.SEED + 1, nn_data.CUT_SALT):
        assert abs(np.corrcoef(uniform, split.hash_uniform(SESSIONS, salt))[0, 1]) < 0.01
    train = split.ranker_mask(SESSIONS, "train")
    for salt in (config.SEED, nn_data.CUT_SALT):
        assert abs(split.hash_uniform(SESSIONS, salt)[train].mean() - 0.5) < 0.01


def test_invalid_arguments_are_rejected():
    with pytest.raises(ValueError):
        split.ranker_mask(SESSIONS, "test")
    with pytest.raises(ValueError):
        split.ranker_mask(SESSIONS, "train", 0)
    with pytest.raises(ValueError):
        split.ranker_mask(SESSIONS, "train", 1.5)


def write_toy_split(root, n=2000):
    for name in ("val_input", "val_labels"):
        (root / name).mkdir()
    events = {"session": np.repeat(np.arange(n, dtype=np.int32), 2), "aid": np.ones(2 * n, dtype=np.int32),
              "ts": np.arange(2 * n, dtype=np.int32), "type": np.zeros(2 * n, dtype=np.int8)}
    labels = pd.DataFrame({"session": np.arange(n, dtype=np.int32), "type": np.zeros(n, dtype=np.int8),
                           "aid": np.ones(n, dtype=np.int32)})
    split.write_events(events, root / "val_input", 0)
    split.write_labels(labels, root / "val_labels", 0)


def test_iter_split_role_keeps_inputs_and_labels_aligned(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SPLIT_DIR", tmp_path)
    write_toy_split(tmp_path)

    def sessions(name, role):
        return np.unique(np.concatenate([p["session"] for p in split.iter_split(name, role=role)]))

    everyone = np.arange(2000, dtype=np.int32)
    for role in ("train", "eval"):
        assert (sessions("val_input", role) == sessions("val_labels", role)).all()
        assert (sessions("val_input", role) == everyone[split.ranker_mask(everyone, role)]).all()
    assert not set(sessions("val_input", "train")) & set(sessions("val_input", "eval"))