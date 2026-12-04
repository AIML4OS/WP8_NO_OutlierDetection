import pytest

from config.config import Config
from src.accumulation_error import AccumulationErrors
from src.data import create_features
from src.data import make_synthetic_df


class SmallConfig(Config):
    # train = 2020-2022, valid = 2023, test = 2024
    years = [2020, 2021, 2022, 2023, 2024]


def make_errors(cfg, df):
    return AccumulationErrors(
        cfg=cfg,
        years=cfg.years,
        type_of_errors=cfg.acc_errors,
        total_error_prct=cfg.bedrifter_med_feil,
        seed=cfg.seed,
    ).create_accumulation_errors(df=df)


def make_features(cfg, df):
    return create_features(
        df=df,
        bedrift=cfg.bedrift,
        omsetning=cfg.omsetning,
        dato=cfg.dato,
        min_periods=cfg.min_periods,
    )


@pytest.fixture(scope="session")
def cfg():
    return SmallConfig


@pytest.fixture(scope="session")
def raw_df(cfg):
    return make_synthetic_df(n_orgs=60, years=cfg.years, seed=cfg.seed)


@pytest.fixture(scope="session")
def df_errors(cfg, raw_df):
    return make_errors(cfg, raw_df.copy())


@pytest.fixture(scope="session")
def df_features(cfg, df_errors):
    return make_features(cfg, df_errors.copy())
