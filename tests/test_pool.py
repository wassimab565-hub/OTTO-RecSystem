import numpy as np
import pandas as pd

from otto.candidates import pool


def frame(session, aids):
    return pd.DataFrame({"session": [session] * len(aids), "aid": aids}).astype("int32")


def test_fills_come_one_after_the_other_after_all_sources():
    sources = [frame(1, [1, 2]), frame(1, [3, 4])]
    out = pool.merge(sources, 10, [frame(1, [5, 6, 1]), frame(1, [7, 8])])
    assert out["aid"].tolist() == [1, 3, 2, 4, 5, 6, 7, 8]


def test_generate_puts_fill_builders_before_popularity():
    events = {"session": np.array([1, 1], dtype=np.int32), "aid": np.array([5, 6], dtype=np.int32)}
    popular = np.arange(100, 110, dtype=np.int32)
    out = pool.generate(events, [lambda e: frame(1, [5])], 5, popular, fill_builders=[lambda e: frame(1, [9, 8])])
    assert out["aid"].tolist() == [5, 9, 8, 100, 101]
