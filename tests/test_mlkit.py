import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes

from mlkit import (
    MODEL_REGISTRY,
    build_preprocessor,
    evaluate_classifier,
    evaluate_regressor,
    get_model,
    impute_missing,
    one_hot_encode,
    scale_features,
    split_data,
    tune_model,
)


def test_split_data_sizes_and_stratify():
    X, y = load_breast_cancer(return_X_y=True)
    X_tr, X_te, y_tr, y_te = split_data(X, y, test_size=0.25)
    assert len(X_tr) + len(X_te) == len(X)
    assert abs(y_te.mean() - y.mean()) < 0.02


def test_impute_uses_train_statistics_only():
    X_tr = np.array([[1.0], [3.0], [np.nan]])
    X_te = np.array([[np.nan]])
    tr, te = impute_missing(X_tr, X_te, strategy="mean")
    assert tr[2, 0] == 2.0
    assert te[0, 0] == 2.0


def test_scale_features_fit_on_train():
    X_tr = np.array([[0.0], [10.0]])
    X_te = np.array([[5.0]])
    tr, te = scale_features(X_tr, X_te)
    assert np.allclose(tr.mean(), 0)
    assert np.allclose(te, [[0.0]])


def test_one_hot_handles_unknown_category():
    tr = np.array([["a"], ["b"]])
    te = np.array([["c"]])
    _, te_enc = one_hot_encode(tr, te)
    assert te_enc.sum() == 0


def test_preprocessor_with_pipeline():
    from sklearn.pipeline import make_pipeline
    df = pd.DataFrame({"age": [20, np.nan, 40, 50], "city": ["A", "B", "A", "C"]})
    y = [0, 1, 0, 1]
    pipe = make_pipeline(build_preprocessor(["age"], ["city"]), get_model("logistic_regression"))
    pipe.fit(df, y)
    assert pipe.predict(df).shape == (4,)


@pytest.mark.parametrize("name", list(MODEL_REGISTRY))
def test_every_registered_model_builds(name):
    assert hasattr(get_model(name), "fit")


def test_unknown_model_name_raises():
    with pytest.raises(ValueError):
        get_model("does_not_exist")


def test_classifier_evaluation_keys():
    X, y = load_breast_cancer(return_X_y=True)
    X_tr, X_te, y_tr, y_te = split_data(X, y)
    model = get_model("logistic_regression").fit(X_tr, y_tr)
    res = evaluate_classifier(model, X_te, y_te)
    assert {"accuracy", "precision", "recall", "f1", "confusion_matrix", "roc_auc"} <= res.keys()
    assert res["accuracy"] > 0.9


def test_regressor_evaluation_keys():
    X, y = load_diabetes(return_X_y=True)
    X_tr, X_te, y_tr, y_te = split_data(X, y, stratify=False)
    model = get_model("linear_regression").fit(X_tr, y_tr)
    res = evaluate_regressor(model, X_te, y_te)
    assert set(res) == {"mae", "rmse", "r2"}


def test_tune_model_returns_best():
    X, y = load_breast_cancer(return_X_y=True)
    search = tune_model(get_model("decision_tree_classifier"),
                        {"max_depth": [2, 4]}, X, y, cv=3, scoring="accuracy")
    assert search.best_params_["max_depth"] in (2, 4)
