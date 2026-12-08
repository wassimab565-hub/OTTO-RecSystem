import numpy as np
import pandas as pd

from otto import config
from otto.candidates import baselines
from otto.data import split
from otto.evaluation import metrics
from otto.models import ranker

K = metrics.K
KINDS = tuple(metrics.TYPE_IDS)


def top_k(session, aid, score, k=K):
    """Best k aids per session by score (ties: smaller aid first), best first."""
    frame = pd.DataFrame({"session": session, "aid": aid, "score": score})
    frame = frame.sort_values(["session", "score", "aid"], ascending=[True, False, True], kind="stable")
    return frame.groupby("session", sort=False).head(k)[["session", "aid"]].reset_index(drop=True)


def pad_with_popular(top, popular, k=K):
    """Sessions with fewer than k aids get popular aids appended (no duplicates)."""
    sessions = top["session"].unique()
    return baselines.fill([top, baselines.popularity_frame(sessions, popular)], k)


def predict_kind(frame, scorer, kind, popular, k=K):
    scores = scorer(frame, kind)
    top = top_k(frame["session"].to_numpy(), frame["aid"].to_numpy(), scores, k)
    return pad_with_popular(top, popular, k)


def pool_scorer(frame, kind):
    """No model: the pool order (smaller pool_rank first)."""
    return -frame["pool_rank"].to_numpy(dtype=np.float64)


def model_scorer(models):
    return lambda frame, kind: ranker.predict(models[kind], frame)


def role_labels(role, scale=1.0):
    parts = (pd.DataFrame(part) for part in split.iter_split("val_labels", role=role, scale=scale))
    return pd.concat(parts, ignore_index=True)


def iter_eval_parts(role, scale=1.0):
    """Parts of features/eval restricted to the sessions of a ranker role (row order kept)."""
    for path in sorted((config.FEATURES_DIR / "eval").glob("part_*.parquet")):
        frame = pd.read_parquet(path)
        keep = split.ranker_mask(frame["session"].to_numpy(), role, scale)
        if keep.any():
            frame = frame.loc[keep].reset_index(drop=True)
            yield frame.drop(columns=[c for c in frame.columns if c.startswith("y_")])


def label_totals(labels):
    """Denominators of the recall: sum of min(20, |labels|) per session and type, from val_labels."""
    return metrics.count_hits(labels, labels.iloc[:0])


def score_predictions(prediction_chunks, labels, k=K):
    """Weighted Recall@20 of predictions given in chunks of whole sessions; labels = val_labels of the same sessions."""
    hits = dict.fromkeys(KINDS, 0)
    for predictions in prediction_chunks:
        chunk = labels[labels["session"].isin(predictions["session"].unique())]
        for name, (part_hits, _) in metrics.count_hits(chunk, predictions, k).items():
            hits[name] += part_hits
    totals = label_totals(labels)
    return metrics.scores_from_counts({name: (hits[name], totals[name][1]) for name in KINDS})


def score(scorer, popular, role, scale=1.0, k=K):
    """Weighted Recall@20 on the sessions of a role: top k per session and type, padded, hits summed over parts."""
    chunks = (baselines.to_predictions([predict_kind(frame, scorer, kind, popular, k) for kind in KINDS])
              for frame in iter_eval_parts(role, scale))
    return score_predictions(chunks, role_labels(role, scale), k)


def session_counts(scorer, popular, role, kind, scale=1.0, k=K):
    """Hits and denominator per session for one type (paired comparisons between variants)."""
    labels = role_labels(role, scale)
    wanted = labels[labels["type"] == metrics.TYPE_IDS[kind]].drop_duplicates(["session", "aid"])
    total = wanted.groupby("session").size().clip(upper=k)
    hits = pd.Series(0, index=total.index, dtype=np.int64)
    for frame in iter_eval_parts(role, scale):
        found = predict_kind(frame, scorer, kind, popular, k).merge(wanted[["session", "aid"]], on=["session", "aid"])
        counts = found.groupby("session").size()
        hits.loc[counts.index] += counts
    return pd.DataFrame({"hits": hits, "total": total}).sort_index()


def recall(counts):
    return counts["hits"].sum() / counts["total"].sum()


def bootstrap_diff(base, other, n_boot=500, seed=config.SEED):
    """Recall(other) - Recall(base) with a 95% interval, resampling sessions (same sessions in both)."""
    if not base.index.equals(other.index):
        raise ValueError("both variants must cover the same sessions")
    gain = (other["hits"] - base["hits"]).to_numpy()
    total = base["total"].to_numpy()
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(gain), len(gain))
        boot[i] = gain[pick].sum() / total[pick].sum()
    low, high = np.percentile(boot, [2.5, 97.5])
    return {"delta": gain.sum() / total.sum(), "low": low, "high": high}
