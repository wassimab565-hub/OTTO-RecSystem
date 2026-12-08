import numpy as np
import pandas as pd
import pytest

from otto.features import aid, build, session, session_aid

END = 30 * 86400


def events(rows):
    s, a, ts, kind = (np.array(col) for col in zip(*rows))
    return {"session": s.astype(np.int32), "aid": a.astype(np.int32),
            "ts": ts.astype(np.int32), "type": kind.astype(np.int8)}


def concat(first, second):
    return {col: np.concatenate([first[col], second[col]]) for col in first}


def pool_of(session_id, aids):
    return pd.DataFrame({"session": np.int32(session_id), "aid": np.array(aids, dtype=np.int32)})


SESSION_ONE = [(1, 5, 100, 0), (1, 6, 160, 1), (1, 5, 400, 0)]


def test_session_features_values():
    out = session.session_features(events(SESSION_ONE + [(2, 7, 50, 0)])).set_index("session")
    row = out.loc[1]
    assert row[["s_len", "s_distinct", "s_clicks", "s_carts", "s_orders"]].tolist() == [3, 2, 2, 1, 0]
    assert row["s_dup_rate"] == pytest.approx(1 / 3) and row["s_duration"] == 300
    assert row["s_gap_last"] == 240 and row["s_last_type"] == 0
    assert np.isnan(out.loc[2, "s_gap_last"]) and out.loc[2, "s_duration"] == 0


def test_leakage_session_features_use_only_the_given_events():
    prefix = events(SESSION_ONE[:2])
    other = events([(2, 8, 0, 0), (2, 9, 10, 2), (2, 9, 20, 2)])
    alone = session.session_features(prefix).set_index("session").loc[1]
    mixed = session.session_features(concat(prefix, other)).set_index("session").loc[1]
    assert alone.equals(mixed) and alone["s_len"] == 2 and alone["s_duration"] == 60


def test_session_aid_features_values_and_pool_order():
    out = session_aid.session_aid_features(events(SESSION_ONE), pool_of(1, [9, 6, 5]))
    assert out.loc[0, session_aid.COLUMNS[:3]].tolist() == [0, 0, 0] and np.isnan(out.loc[0, "sa_since_last"])
    assert out.loc[1].tolist() == [0, 1, 0, 1, 240, 240]
    assert out.loc[2].tolist() == [2, 0, 0, 0, 0, 300]


def test_leakage_session_aid_features_ignore_events_after_the_cut():
    full = events(SESSION_ONE + [(1, 99, 500, 1)])
    prefix = {col: values[:3] for col, values in full.items()}
    out = session_aid.session_aid_features(prefix, pool_of(1, [99]))
    assert out.loc[0, session_aid.COLUMNS[:3]].tolist() == [0, 0, 0] and np.isnan(out.loc[0, "sa_since_last"])
    other = events([(2, 5, 0, 1)])
    mixed = session_aid.session_aid_features(concat(prefix, other), pool_of(1, [5]))
    assert mixed.loc[0, "sa_clicks"] == 2 and mixed.loc[0, "sa_carts"] == 0


HISTORY = [(1, 1, END - 100, 0), (1, 1, END - 50, 1), (2, 2, END - 3 * 86400, 0), (3, 3, END - 10 * 86400, 2)]


def test_aid_table_percentiles_shares_and_trend():
    table = aid.aid_table(aid.aid_counts([events(HISTORY)], END), n_aids=5)
    assert table.loc[1, "a_pct_1d"] == 1.0 and table.loc[2, "a_pct_1d"] < 1.0
    assert table.loc[1, "a_cart_share"] == 0.5 and table.loc[3, "a_order_share"] == 1.0
    assert table.loc[1, "a_trend_7d"] == pytest.approx(4 / 3) and table.loc[3, "a_trend_7d"] == 0
    assert np.isnan(table.loc[4, "a_cart_share"]) and np.isnan(table.loc[0, "a_trend_7d"])


def test_leakage_aid_table_uses_only_the_given_history():
    later = events([(50, 4, END - 10, 1)])
    before = aid.aid_table(aid.aid_counts([events(HISTORY)], END), n_aids=5)
    after = aid.aid_table(aid.aid_counts([events(HISTORY), later], END), n_aids=5)
    assert np.isnan(before.loc[4, "a_cart_share"]) and after.loc[4, "a_cart_share"] == 1.0


def test_aid_features_follow_the_pool_order():
    table = aid.aid_table(aid.aid_counts([events(HISTORY)], END), n_aids=5)
    out = aid.aid_features(pool_of(1, [3, 1]), table)
    assert out.loc[0, "a_order_share"] == 1.0 and out.loc[1, "a_cart_share"] == 0.5


def test_pool_features_normalise_scores_per_session():
    pool = pd.DataFrame({"session": [1, 1, 2], "aid": [5, 6, 5], "pool_rank": [0, 1, 0],
                         "v_rank": [0, 1, 0], "v_score": [4.0, 2.0, 10.0]})
    out = build.pool_features(pool)
    assert out["v_score_ratio"].tolist() == [1.0, 0.5, 1.0] and "v_score" not in out
    alone = build.pool_features(pool[pool["session"] == 1].reset_index(drop=True))
    assert alone["v_score_ratio"].tolist() == [1.0, 0.5]


def test_build_keeps_pool_order_and_does_not_depend_on_other_sessions():
    table = aid.aid_table(aid.aid_counts([events(HISTORY)], END), n_aids=10)
    mine, other = events(SESSION_ONE), events([(2, 7, 50, 0), (2, 5, 90, 1)])
    pool = pd.DataFrame({"session": [1, 1, 2, 2], "aid": [6, 9, 5, 3], "pool_rank": [0, 1, 0, 1]})

    def cosine(ev, p):
        return (p["aid"].to_numpy() + 10 * p["session"].to_numpy()) / 100

    both = build.build(concat(mine, other), pool, table, cosine)
    alone = build.build(mine, pool[pool["session"] == 1], table, cosine)
    assert both[["session", "aid"]].values.tolist() == pool[["session", "aid"]].values.tolist()
    assert both.iloc[:2].reset_index(drop=True).equals(alone)
    assert both.drop(columns=["session", "aid"]).dtypes.eq(np.float32).all()
    assert both["nn_cosine"].tolist() == pytest.approx([0.16, 0.19, 0.25, 0.23])
