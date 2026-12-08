from otto import config
from otto.data import load, split


def sampled(parts, fraction):
    for part in parts:
        if fraction is not None:
            part = split.select(part, split.sample_mask(part["session"], fraction))
        yield part


def history_parts(mode, fraction=None):
    """Events that statistics are built from: train period (val) or the full train (test)."""
    if mode == "val":
        return split.iter_split("train_period", fraction)
    return sampled(load.iter_parts("train"), fraction)


def input_parts(mode, fraction=None):
    """Truncated sessions to predict: validation input (val) or test.jsonl (test)."""
    if mode == "val":
        return split.iter_split("val_input", fraction)
    return sampled(load.iter_parts("test"), fraction)


def history_end_ts(mode):
    split_ts = split.find_split_ts()
    return split_ts if mode == "val" else split_ts + config.VAL_DAYS * load.SECONDS_PER_DAY
