import numpy as np
import pandas as pd

from src.accumulation_error import AccumulationErrors
from src.data import make_synthetic_df
from src.data.time_features import prepare_data_with_test
from tests.conftest import make_errors
from tests.conftest import make_features


def test_synthetic_data():
    df = make_synthetic_df(n_orgs=5, years=[2022, 2023], seed=1)

    assert list(df.columns) == ["orgnrb", "periode", "oms", "nace"]
    assert len(df) == 5 * 24
    assert (df["oms"] >= 0).all()


def test_error_formulas(cfg):
    gen = AccumulationErrors(cfg, cfg.years, ["cumulative_sum"], 0.1)
    values = np.array([1.0, 2.0, 3.0, 4.0])

    np.testing.assert_array_equal(gen._cumulative(values), [1, 3, 6, 10])
    np.testing.assert_array_equal(gen._cascading(values), [1, 3, 7, 15])


def test_error_label_marks_changed_values(cfg, df_errors):
    changed = df_errors[cfg.omsetning] != df_errors[f"{cfg.omsetning}_original"]

    assert changed.any()
    assert (df_errors[cfg.error_col] == changed.astype(int)).all()


def test_same_seed_gives_same_errors(cfg, raw_df):
    pd.testing.assert_frame_equal(make_errors(cfg, raw_df.copy()), make_errors(cfg, raw_df.copy()))


def test_time_features(cfg):
    df = pd.DataFrame({
        "orgnrb": ["a"] * 4,
        "periode": pd.date_range("2020-01-01", periods=4, freq="MS"),
        "oms": [10.0, 20.0, 30.0, 40.0],
    })
    out = make_features(cfg, df)

    np.testing.assert_array_equal(out["turnover_lag_1"], [np.nan, 10, 20, 30])
    np.testing.assert_array_equal(out["mom_change"], [np.nan, 10, 10, 10])


def test_split_is_temporal_and_has_no_labels(cfg, df_features):
    split = prepare_data_with_test(df=df_features, cfg=cfg)
    dates = df_features[cfg.dato]
    masks = split["masks"]

    assert dates[masks["train"]].max() < pd.Timestamp(cfg.split_date)
    assert dates[masks["test"]].min() >= pd.Timestamp(cfg.test_date)
    assert cfg.error_col not in split["feature_cols"]
    assert f"{cfg.omsetning}_original" not in split["feature_cols"]
