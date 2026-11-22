import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, Ridge, SGDRegressor, Lasso

import mlkit as mk


@pytest.fixture
def housing():
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({
        "CRIM": rng.random(n), "ZN": rng.random(n) * 100, "INDUS": rng.random(n) * 20,
        "RIVERSIDE": rng.integers(0, 2, n).astype(object),
        "POLINDEX": rng.random(n), "RM": rng.normal(6, 1, n).round(2).astype(object),
        "AGE": rng.integers(1, 100, n).astype(object), "DIS": rng.random(n) * 10,
        "HIGHWAYCOUNT": rng.integers(1, 10, n), "TAX": rng.random(n) * 700,
        "PTRATIO": rng.random(n) * 20, "IMM": rng.random(n) * 400, "BPL": rng.random(n) * 30,
    })
    df["PRICE"] = (5 * df["RM"].astype(float) - 0.1 * df["AGE"].astype(float)
                   + rng.normal(0, 2, n) - 5).clip(1, 50)
    df.loc[:4, "RM"] = "?"
    df.loc[5:7, "AGE"] = "?"
    df.loc[8:9, "RIVERSIDE"] = "?"
    return df


def test_exploration(housing):
    df = housing
    assert mk.n_samples(df) == 200
    assert mk.count_missing(df, "RM", ["?"]) == 5
    assert list(mk.find_unknown_values(df, "AGE").index) == ["?"]
    clean = mk.replace_unknown_with_nan(df, {"RM": ["?"], "AGE": ["?"], "RIVERSIDE": ["?"]})
    assert clean["RM"].isna().sum() == 5
    expected = ((clean.RIVERSIDE == 1) & (clean.AGE <= 50)).sum()
    assert mk.count_query(clean, "RIVERSIDE == 1 and AGE <= 50",
                          dropna_cols=["RIVERSIDE", "AGE"]) == expected
    assert mk.count_in_values(df, "HIGHWAYCOUNT", [6, 7, 8]) == df.HIGHWAYCOUNT.between(6, 8).sum()
    assert mk.count_at_least(clean, "RM", 5) == (clean.RM >= 5).sum()
    assert mk.top_n_mean(df, "PRICE", 10) == pytest.approx(df.PRICE.sort_values().tail(10).mean())


def test_bins_left_inclusive():
    df = pd.DataFrame({"PRICE": [9.99, 10, 19.99, 20, 40, 55]})
    inf = float("inf")
    out = mk.add_bins_column(df, "PRICE", "CATEGORY", [-inf, 10, 20, 30, 40, inf], [1, 2, 3, 4, 5])
    assert list(out.CATEGORY) == [1, 2, 2, 3, 5, 5]
    assert mk.most_frequent_value(out, "CATEGORY")[1] == 2


def test_ordered_preprocessing(housing):
    clean = mk.replace_unknown_with_nan(housing, {"RM": ["?"], "AGE": ["?"], "RIVERSIDE": ["?"]})
    X_tr, X_te, y_tr, y_te = mk.split_train_test(clean, target="PRICE", test_size=0.3, random_state=0)
    assert len(X_tr) == 140
    spec = [(c, ["minmax"]) for c in ["CRIM", "ZN"]] + [("INDUS", ["standard"])] + \
           [(c, ["minmax"]) for c in ["POLINDEX", "DIS", "HIGHWAYCOUNT", "TAX", "PTRATIO", "IMM", "BPL"]] + \
           [("RM", ["impute_median", "minmax"]), ("AGE", ["impute_mean", "minmax"]),
            ("RIVERSIDE", ["impute_most_frequent", "onehot"])]
    rep = mk.transform_report(mk.ordered_column_transformer(spec), X_tr, X_te)
    assert rep["n_features"] == 14
    assert not np.isnan(rep["X_test_t"]).any()
    assert rep["X_train_t"][:, 0].min() == 0 and rep["X_train_t"][:, 0].max() == 1


def test_model_building():
    from sklearn.datasets import make_regression
    X, y = make_regression(n_samples=200, n_features=6, noise=5, random_state=0)
    X_tr, X_te, y_tr, y_te = mk.split(X, y)
    model, r2 = mk.fit_and_score(Ridge(alpha=10), X_tr, y_tr, X_te, y_te)
    assert r2 > 0.8
    imp = mk.coefficient_importance(model)
    assert imp["most_important_index"] == int(np.argmax(np.abs(model.coef_)))

    search = mk.grid_search(SGDRegressor(random_state=42),
                            {"penalty": ["l1", "l2"], "alpha": [1e-4, 1e-2]},
                            X_tr, y_tr, cv=3, scoring="neg_mean_absolute_error")
    assert search.best_params_["penalty"] in ("l1", "l2")
    assert mk.score(search, X_te, y_te, "mae") > 0

    pca_search = mk.grid_search(mk.pca_lasso_pipeline(),
                                {"pca__n_components": [0.9, 0.95], "lasso__alpha": [1, 0.01]},
                                X_tr, y_tr, cv=3, scoring="neg_mean_absolute_error")
    eig, ratio = mk.first_component_variance(pca_search)
    assert eig > 0 and 0 < ratio <= 1

    poly = mk.polynomial_pipeline(Lasso(alpha=1, warm_start=True, random_state=0))
    _, r2_poly = mk.fit_and_score(poly, X_tr, y_tr, X_te, y_te)
    assert r2_poly > 0.5

    removed, _ = mk.rfe_eliminated(LinearRegression(), pd.DataFrame(X, columns=list("abcdef")), y)
    assert len(removed) == 1 and removed[0] in "abcdef"


def test_truncate():
    assert mk.truncate(0.12399) == 0.123
    assert mk.truncate(-1.9999, 2) == -1.99


def test_info(capsys):
    mk.INFO(markdown=False)
    full = capsys.readouterr().out
    assert "Part A" in full and "rfe_eliminated" in full
    mk.INFO("pca", markdown=False)
    part = capsys.readouterr().out
    assert "pca_lasso_pipeline" in part and "count_query" not in part
    mk.INFO("zzz_nothing", markdown=False)
    assert "No entries match" in capsys.readouterr().out
