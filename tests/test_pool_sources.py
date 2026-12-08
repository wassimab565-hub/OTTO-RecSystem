import numpy as np
import pandas as pd

from otto.candidates import pool


def frame(session, aids, scores=None):
    data = {"session": [session] * len(aids), "aid": aids}
    if scores is not None:
        data["score"] = scores
    return pd.DataFrame(data).astype({"session": "int32", "aid": "int32"})


def events(*sessions):
    return {"session": np.array(sessions, dtype=np.int32), "aid": np.zeros(len(sessions), dtype=np.int32)}


def test_ranks_and_scores_per_source_with_nan_when_absent():
    first = frame(1, [3, 4], [0.9, 0.5])
    second = frame(1, [5, 3, 6], [2.0, 1.0, 0.5])
    out = pool.with_sources(pool.merge([first, second], 10), {"a": first, "b": second})
    row = out.set_index("aid")
    assert out["aid"].tolist() == [3, 5, 4, 6] and out["pool_rank"].tolist() == [0, 1, 2, 3]
    assert row.loc[3, ["a_rank", "b_rank"]].tolist() == [0, 1]
    assert np.isclose(row.loc[3, "a_score"], 0.9) and np.isclose(row.loc[3, "b_score"], 1.0)
    assert np.isnan(row.loc[5, "a_rank"]) and np.isnan(row.loc[5, "a_score"])
    assert row.loc[4, "a_rank"] == 1 and np.isnan(row.loc[4, "b_rank"])
    assert row.loc[6, "b_rank"] == 2


def test_generate_with_names_keeps_the_same_pool_and_adds_popularity():
    ev = events(1, 2)
    popular = np.arange(100, 110, dtype=np.int32)
    builders = [lambda e: frame(1, [5, 6], [1.0, 0.5]).pipe(lambda f: pd.concat([f, frame(2, [7], [1.0])]))]
    plain = pool.generate(ev, builders, 4, popular)
    named = pool.generate(ev, builders, 4, popular, names=["visited"])
    assert named[["session", "aid"]].equals(plain)
    assert (named.groupby("session")["pool_rank"].apply(list).map(lambda r: r == [0, 1, 2, 3])).all()
    row = named[named["session"] == 1].set_index("aid")
    assert row.loc[5, "visited_rank"] == 0 and np.isnan(row.loc[100, "visited_rank"])
    assert row.loc[100, "popular_rank"] == 0 and np.isnan(row.loc[5, "popular_rank"])


def test_fill_builder_gets_its_own_columns_and_names_are_checked():
    ev = events(1)
    popular = np.arange(100, 110, dtype=np.int32)
    out = pool.generate(ev, [lambda e: frame(1, [5], [1.0])], 3, popular,
                        fill_builders=[lambda e: frame(1, [9, 8], [0.7, 0.6])], names=["v", "nn"])
    assert out["aid"].tolist() == [5, 9, 8]
    assert out["nn_rank"].tolist()[1:] == [0, 1] and np.isnan(out["nn_rank"].iloc[0])
    try:
        pool.generate(ev, [lambda e: frame(1, [5], [1.0])], 3, popular, names=["v", "extra"])
    except ValueError:
        return
    raise AssertionError("wrong number of names must raise")



def test_empty_popular_gives_short_pools_without_a_popularity_column():
    out = pool.generate(events(1), [lambda e: frame(1, [5, 6], [1.0, 0.5])], 10,
                        np.array([], dtype=np.int32), names=["v"])
    assert out["aid"].tolist() == [5, 6] and "popular_rank" not in out