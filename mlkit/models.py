"""Model registry so models can be created by name."""
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

MODEL_REGISTRY = {
    "linear_regression": lambda: LinearRegression(),
    "logistic_regression": lambda: LogisticRegression(max_iter=1000),
    "decision_tree_classifier": lambda: DecisionTreeClassifier(max_depth=5, random_state=42),
    "decision_tree_regressor": lambda: DecisionTreeRegressor(max_depth=5, random_state=42),
    "random_forest_classifier": lambda: RandomForestClassifier(n_estimators=200, random_state=42),
    "random_forest_regressor": lambda: RandomForestRegressor(n_estimators=200, random_state=42),
    "gradient_boosting_classifier": lambda: HistGradientBoostingClassifier(random_state=42),
    "gradient_boosting_regressor": lambda: HistGradientBoostingRegressor(random_state=42),
    "knn_classifier": lambda: KNeighborsClassifier(n_neighbors=5),
    "knn_regressor": lambda: KNeighborsRegressor(n_neighbors=5),
}


def get_model(name):
    """Return a new, unfitted model from MODEL_REGISTRY by name.

    Run get_model() with no valid name to see the available names in the error message.
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Choose from: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name]()
