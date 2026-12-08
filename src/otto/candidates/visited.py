import numpy as np
import pandas as pd

from otto.data import split

TYPE_WEIGHT = np.array([1.0, 6.0, 3.0])  # click, cart, order (experimental starting values)


def candidates(events, n):
    """Aids already seen in the session, ranked by type weight divided by (1 + events since)."""
    session = events["session"]
    lengths, starts, session_idx = split.session_layout(session)
    from_end = lengths[session_idx] - 1 - (np.arange(len(session)) - starts[session_idx])
    score = TYPE_WEIGHT[events["type"]] / (1.0 + from_end)
    frame = pd.DataFrame({"session": session, "aid": events["aid"], "score": score})
    frame = frame.groupby(["session", "aid"], as_index=False)["score"].sum()
    frame = frame.sort_values(["session", "score", "aid"], ascending=[True, False, True])
    return frame.groupby("session", sort=False).head(n).reset_index(drop=True)
