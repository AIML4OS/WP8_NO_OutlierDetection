import numpy as np

from src.HB_and_accumulation_models import evaluate_hb_and_accumulation
from src.HB_and_accumulation_models import find_optimal_parameters
from src.models import AccumulationIsoFor
from src.models import AccumulationLGBM


def _check_metrics(metrics):
    for name in ["f1_score", "precision", "recall"]:
        assert 0.0 <= metrics[name] <= 1.0


def test_lightgbm(cfg, df_features):
    res = AccumulationLGBM(df=df_features, cfg=cfg).fit_predict(
        eval_on="test", n_estimators=50, num_leaves=15
    )

    assert res["y_pred"].shape == res["y_true"].shape
    assert set(np.unique(res["y_pred"])) <= {0, 1}


def test_isolation_forest(cfg, df_features):
    scores = AccumulationIsoFor(df=df_features, cfg=cfg).evaluate(n_estimators=50, contamination=0.05)

    assert set(scores) == {"valid", "test"}
    for s in scores.values():
        _check_metrics(s["metrics"])


def test_hb_and_accumulation(cfg, df_features):
    grid = dict(industries=["45", "47"], u_values=[0.5], c_values=[7.0], a_values=[0.05], error_values=[0.8])
    params = find_optimal_parameters(df_features, cfg=cfg, **grid)
    results = evaluate_hb_and_accumulation(
        df_features, params["hb"], params["accumulation"], cfg=cfg, industries=grid["industries"]
    )

    for method in ["hb", "accumulation"]:
        assert set(results[method]) == {"valid", "test"}
        for res in results[method].values():
            _check_metrics(res["overall"])
