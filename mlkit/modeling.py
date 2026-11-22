"""Model-building helpers: fit and score, coefficients, grid search, PCA, polynomial, RFE."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import RFE
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

METRICS = {
    "r2": r2_score,
    "mae": mean_absolute_error,
    "mse": mean_squared_error,
    "rmse": lambda y, p: float(np.sqrt(mean_squared_error(y, p))),
}


def load_xy(path, **read_csv_kwargs):
    """Read a CSV where the first row is the header and the LAST column is the target."""
    df = pd.read_csv(path, **read_csv_kwargs)
    return df.iloc[:, :-1], df.iloc[:, -1]


def split(X, y, test_size=0.3, random_state=42, **kwargs):
    """train_test_split with the usual defaults. Returns X_train, X_test, y_train, y_test."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state, **kwargs)


def score(model, X, y, metric="r2"):
    """Score a fitted model (or pipeline / grid search) on data: r2, mae, mse or rmse."""
    return METRICS[metric](y, model.predict(X))


def fit_and_score(model, X_train, y_train, X_test, y_test, metric="r2"):
    """Fit on train, return (fitted_model, test score)."""
    model.fit(X_train, y_train)
    return model, score(model, X_test, y_test, metric)


def _final_estimator(model):
    if hasattr(model, "best_estimator_"):
        model = model.best_estimator_
    if isinstance(model, Pipeline):
        model = model.steps[-1][1]
    return model


def coefficient_importance(model, feature_names=None):
    """Rank features by the absolute size of their coefficients (intercept ignored).

    Returns a dict: most_important_index, least_important_index, and a sorted table.
    Indexes start from 0. Works with linear models, pipelines and grid searches.
    """
    coef = np.ravel(_final_estimator(model).coef_)
    abs_coef = np.abs(coef)
    names = list(feature_names) if feature_names is not None else list(range(len(coef)))
    table = (pd.DataFrame({"feature": names, "coef": coef, "abs_coef": abs_coef})
             .sort_values("abs_coef", ascending=False))
    return {
        "most_important_index": int(np.argmax(abs_coef)),
        "least_important_index": int(np.argmin(abs_coef)),
        "table": table,
    }


def grid_search(estimator, param_grid, X_train, y_train, cv=5, scoring=None, n_jobs=None):
    """Fit GridSearchCV. Read .best_params_, .best_score_ and .best_estimator_ afterwards.

    For pipelines, name parameters as "<step>__<param>", e.g. {"lasso__alpha": [1, 0.1]}.
    """
    search = GridSearchCV(estimator, param_grid, cv=cv, scoring=scoring, n_jobs=n_jobs)
    search.fit(X_train, y_train)
    return search


def pca_pipeline(estimator, n_components=None):
    """Pipeline of PCA followed by an estimator. Step names: 'pca' and 'model'.

    Grid keys: "pca__n_components", "model__alpha", ...
    """
    return Pipeline([("pca", PCA(n_components=n_components)), ("model", estimator)])


def pca_lasso_pipeline():
    """Shortcut: PCA -> Lasso, step names 'pca' and 'lasso'."""
    return Pipeline([("pca", PCA()), ("lasso", Lasso())])


def first_component_variance(model):
    """Variance explained by the first principal component.

    Accepts a fitted PCA, a pipeline containing a step named 'pca', or a grid search.
    Returns (explained_variance_ i.e. eigenvalue, explained_variance_ratio_).
    """
    if hasattr(model, "best_estimator_"):
        model = model.best_estimator_
    pca = model.named_steps["pca"] if isinstance(model, Pipeline) else model
    return float(pca.explained_variance_[0]), float(pca.explained_variance_ratio_[0])


def polynomial_pipeline(estimator, degree=2, interaction_only=False, include_bias=True):
    """Pipeline of PolynomialFeatures followed by an estimator. Step names: 'poly', 'model'."""
    poly = PolynomialFeatures(degree=degree, interaction_only=interaction_only,
                              include_bias=include_bias)
    return Pipeline([("poly", poly), ("model", estimator)])


def rfe_eliminated(estimator, X, y, n_eliminate=1, feature_names=None):
    """Run recursive feature elimination and return the features it removed.

    Keeps (n_features - n_eliminate) features. Returns a list of names
    (column names if X is a DataFrame, otherwise indexes) plus the fitted RFE.
    """
    n_features = X.shape[1]
    if feature_names is None:
        feature_names = list(X.columns) if hasattr(X, "columns") else list(range(n_features))
    rfe = RFE(estimator, n_features_to_select=n_features - n_eliminate).fit(X, y)
    removed = [name for name, keep in zip(feature_names, rfe.support_) if not keep]
    return removed, rfe
