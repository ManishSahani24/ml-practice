"""Hyperparameter search helpers."""
from sklearn.model_selection import GridSearchCV


def tune_model(estimator, param_grid, X_train, y_train, cv=5, scoring=None):
    """Search all parameter combinations with cross-validation.

    Returns the fitted GridSearchCV object. Use .best_estimator_, .best_params_
    and .best_score_ to inspect the result.
    """
    search = GridSearchCV(estimator, param_grid=param_grid, cv=cv, scoring=scoring)
    search.fit(X_train, y_train)
    return search
