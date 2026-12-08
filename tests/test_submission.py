import numpy as np
import pandas as pd
import pytest

from otto.data import submission


def predictions(sessions, offset=0):
    rows = [(s, t, 1000 * s + t * 100 + i + offset) for s in sessions for t in range(3) for i in range(20)]
    return pd.DataFrame(rows, columns=["session", "type", "aid"]).astype(
        {"session": "int32", "type": "int8", "aid": "int32"})


def sample_file(path, sessions):
    keys = [f"{s}_{name}" for s in sessions for name in submission.TYPE_NAMES]
    pd.DataFrame({"session_type": keys, "labels": "1 2 3"}).to_csv(path, index=False)


def test_format_lines():
    lines = submission.format_lines(predictions([42]))
    assert [line.split(",")[0] for line in lines] == ["42_clicks", "42_carts", "42_orders"]
    assert lines[0].split(",")[1] == " ".join(str(42000 + i) for i in range(20))


def test_wrong_number_of_predictions_is_rejected():
    with pytest.raises(ValueError):
        submission.format_lines(predictions([1]).iloc[:-1])


def test_write_and_check_roundtrip(tmp_path):
    sample_file(tmp_path / "sample.csv", [1, 2, 3])
    out = tmp_path / "sub.csv"
    submission.write_submission([predictions([2, 1]), predictions([3])], out)
    submission.check_submission(out, tmp_path / "sample.csv")
    assert out.read_text().splitlines()[0] == "session_type,labels"


def test_check_rejects_missing_rows(tmp_path):
    sample_file(tmp_path / "sample.csv", [1, 2])
    out = tmp_path / "sub.csv"
    submission.write_submission([predictions([1])], out)
    with pytest.raises(ValueError):
        submission.check_submission(out, tmp_path / "sample.csv")
