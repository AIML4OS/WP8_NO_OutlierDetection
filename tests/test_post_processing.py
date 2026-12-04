import numpy as np
import pandas as pd

from src.models.post_processing import _filter_runs
from src.models.post_processing import postprocess_consecutive


def test_short_runs_removed_and_long_runs_truncated():
    preds = np.array([1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1])
    out = _filter_runs(preds, min_duration=3, max_duration=4)

    np.testing.assert_array_equal(out, [0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0])


def test_output_follows_input_row_order(cfg):
    # Unit b comes first in the input, unit a last.
    df = pd.DataFrame({
        "orgnrb": ["b"] * 4 + ["a"] * 4,
        "periode": pd.to_datetime(["2020-01-01", "2020-02-01", "2020-03-01", "2020-04-01"] * 2),
    })
    preds = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    out = postprocess_consecutive(df, preds, cfg, min_duration=3, max_duration=12)

    np.testing.assert_array_equal(out, preds)
