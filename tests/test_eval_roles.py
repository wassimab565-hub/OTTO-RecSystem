import numpy as np
import pytest

from otto import config
from otto.data import split

SESSIONS = np.arange(200_000, dtype=np.int32)


def test_dev_and_final_are_disjoint_halves_of_eval():
    dev, final = split.ranker_mask(SESSIONS, "eval_dev"), split.ranker_mask(SESSIONS, "eval_final")
    evaluation, train = split.ranker_mask(SESSIONS, "eval"), split.ranker_mask(SESSIONS, "train")
    assert not (dev & final).any() and ((dev | final) == evaluation).all()
    assert not ((dev | final) & train).any()
    assert abs(dev.mean() - config.RANKER_EVAL_SHARE / 2) < 0.003
    assert abs(final.mean() - config.RANKER_EVAL_SHARE / 2) < 0.003


def test_scale_gives_nested_subsets_for_dev_and_final():
    for role in ("eval_dev", "eval_final"):
        full, half = split.ranker_mask(SESSIONS, role), split.ranker_mask(SESSIONS, role, 0.5)
        assert not (half & ~full).any()
        assert abs(half.mean() - full.mean() / 2) < 0.003


def test_unknown_role_is_rejected():
    with pytest.raises(ValueError):
        split.ranker_mask(SESSIONS, "dev")
