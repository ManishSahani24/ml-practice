"""Column-by-column preprocessing that keeps the output columns in the order you specify."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

STEP_FACTORY = {
    "minmax": MinMaxScaler,
    "standard": StandardScaler,
    "onehot": lambda: OneHotEncoder(handle_unknown="ignore"),
    "impute_mean": lambda: SimpleImputer(strategy="mean"),
    "impute_median": lambda: SimpleImputer(strategy="median"),
    "impute_most_frequent": lambda: SimpleImputer(strategy="most_frequent"),
}


def make_step(name):
    """Create one transformer from its short name (see STEP_FACTORY for names)."""
    if name not in STEP_FACTORY:
        raise ValueError(f"Unknown step '{name}'. Choose from: {sorted(STEP_FACTORY)}")
    return STEP_FACTORY[name]()


def ordered_column_transformer(spec, remainder="drop"):
    """Build a ColumnTransformer from an ordered list of (column, [steps]).

    Each column gets its own transformer, so output columns follow exactly the order
    in `spec`. Steps for one column run left to right (e.g. impute, then scale).

    Example:
        spec = [
            ("CRIM", ["minmax"]),
            ("INDUS", ["standard"]),
            ("RM", ["impute_median", "minmax"]),
            ("RIVERSIDE", ["impute_most_frequent", "onehot"]),
        ]
    Columns not listed are dropped (remainder="drop"); use remainder="passthrough" to keep them.
    """
    transformers = []
    for col, steps in spec:
        cols = [col] if isinstance(col, str) else list(col)
        estimators = [make_step(s) for s in steps]
        est = estimators[0] if len(estimators) == 1 else make_pipeline(*estimators)
        transformers.append(("_".join(map(str, cols)), est, cols))
    return ColumnTransformer(transformers, remainder=remainder, sparse_threshold=0)


def transform_report(transformer, X_train, X_test):
    """Fit on train, transform both sets, and report feature count and test-set mean.

    Returns a dict with X_train_t, X_test_t, n_features, test_mean
    (test_mean is the mean of every value in the transformed test matrix).
    """
    X_train_t = transformer.fit_transform(X_train)
    X_test_t = transformer.transform(X_test)
    return {
        "X_train_t": X_train_t,
        "X_test_t": X_test_t,
        "n_features": X_train_t.shape[1],
        "test_mean": float(np.mean(X_test_t)),
    }
