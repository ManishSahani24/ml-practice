"""Data splitting and preprocessing helpers."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def split_data(X, y, test_size=0.2, stratify=True, random_state=42):
    """Split features and target into train and test sets.

    Set stratify=True for classification so class proportions match in both sets.
    Returns X_train, X_test, y_train, y_test.
    """
    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if stratify else None,
    )


def impute_missing(X_train, X_test, strategy="median"):
    """Fill missing values using statistics learned from the training data only.

    strategy: "mean", "median", "most_frequent" or "constant".
    Returns the filled X_train and X_test.
    """
    imputer = SimpleImputer(strategy=strategy)
    return imputer.fit_transform(X_train), imputer.transform(X_test)


def scale_features(X_train, X_test):
    """Standardize features to mean 0 and standard deviation 1 (fit on train only).

    Returns the scaled X_train and X_test.
    """
    scaler = StandardScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_test)


def one_hot_encode(X_train, X_test):
    """Convert categorical columns to 0/1 columns (fit on train only).

    Categories that appear only in the test set are encoded as all zeros.
    Returns dense arrays for X_train and X_test.
    """
    encoder = OneHotEncoder(handle_unknown="ignore")
    return (encoder.fit_transform(X_train).toarray(),
            encoder.transform(X_test).toarray())


def build_preprocessor(numeric_cols, categorical_cols, impute_strategy="median"):
    """Build a ColumnTransformer that handles numeric and categorical columns.

    Numeric columns: impute, then scale.
    Categorical columns: one-hot encode.
    Pass the result to a Pipeline so it is fit only on training data.
    """
    numeric = make_pipeline(SimpleImputer(strategy=impute_strategy), StandardScaler())
    categorical = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer([
        ("num", numeric, list(numeric_cols)),
        ("cat", categorical, list(categorical_cols)),
    ])
