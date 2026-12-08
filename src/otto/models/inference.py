from functools import partial

from otto import config
from otto.candidates import baselines, covisit_weighted, covisitation, pool, visited
from otto.data import sources
from otto.evaluation import ranker_eval, validation
from otto.features import aid, build

N = 200
SCHEMES = covisit_weighted.SCHEMES


def history(mode, n=N):
    """Aid statistics and popular aids from the history of the mode (train period in val, full train in test)."""
    end_ts = sources.history_end_ts(mode)
    counts = aid.aid_counts(sources.history_parts(mode), end_ts)
    return {"end_ts": end_ts, "table": aid.aid_table(counts), "popular": pool.popular_aids(counts[7], n)}


def matrices(mode, end_ts):
    """Co-visitation matrices of the mode: loaded if saved, otherwise built from the history and saved."""
    out = {}
    for scheme in SCHEMES:
        path = config.PROCESSED_DIR / f"covisit_{scheme}_{mode}.npz"
        if not path.exists():
            covisitation.save(covisit_weighted.build(sources.history_parts(mode), end_ts, scheme), path)
        out[scheme] = covisitation.load(path)
    return out


def make_generate(mats, popular, n=N):
    """Pool of a chunk of sessions with the columns of P5: visited + co-visitation, no popularity fill."""
    builders = [partial(visited.candidates, n=n)]
    builders += [partial(covisit_weighted.candidates, matrix=mats[scheme], n=n) for scheme in SCHEMES]
    return partial(pool.generate, builders=builders, n=n, popular=popular[:0], names=["visited", *SCHEMES])


def make_cosine():
    """NN cosine of the P4 model (the same model in val and test)."""
    from otto.candidates import nn
    from otto.features import nn_cosine
    from otto.models import nn_model

    model = nn_model.load(config.MODELS_DIR / "nn.pt")
    return partial(nn_cosine.cosine, model=model, index=nn.build_index(model))


def predict_chunks(parts, generate, table, cosine, scorer, popular, chunk_sessions=20_000):
    """Top 20 per session and type, chunk by chunk, from input events (val_input or test.jsonl) only."""
    for part in parts:
        for events in validation.iter_chunks(part, chunk_sessions):
            frame = build.build(events, generate(events), table, cosine)
            yield baselines.to_predictions(
                [ranker_eval.predict_kind(frame, scorer, kind, popular) for kind in ranker_eval.KINDS])
