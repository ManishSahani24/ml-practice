"""Data exploration helpers: counting, averaging, missing values, binning, splitting."""
import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(path, **read_csv_kwargs):
    """Read a CSV file into a DataFrame. Pass index_col=0 only if the file has an index column."""
    return pd.read_csv(path, **read_csv_kwargs)


def n_samples(df):
    """Number of rows (samples) in the dataset."""
    return len(df)


def column_mean(df, col):
    """Average of a numeric column (missing values are skipped)."""
    return pd.to_numeric(df[col], errors="coerce").mean()


def count_at_least(df, col, value):
    """How many rows have df[col] >= value (e.g. houses with 5 or more rooms)."""
    return int((pd.to_numeric(df[col], errors="coerce") >= value).sum())


def top_n_mean(df, col, n=10):
    """Average of the n largest values of a column (e.g. top 10 most expensive houses)."""
    return pd.to_numeric(df[col], errors="coerce").nlargest(n).mean()


def find_unknown_values(df, col):
    """Show entries in a column that are not numbers (like '?', 'NA', 'unknown') with their counts.

    Run this first to discover which markers mean "missing" in a column.
    """
    s = df[col]
    as_num = pd.to_numeric(s, errors="coerce")
    return s[as_num.isna() & s.notna()].value_counts()


def count_missing(df, col, unknown_values=()):
    """Count NaN values plus any extra markers that mean "unknown" (e.g. unknown_values=['?'])."""
    s = df[col]
    return int((s.isna() | s.isin(list(unknown_values))).sum())


def replace_unknown_with_nan(df, unknown_map):
    """Return a copy where unknown markers become NaN, then convert those columns to numbers.

    unknown_map: {"RM": ["?"], "AGE": ["?", "unknown"], ...}
    """
    out = df.copy()
    for col, markers in unknown_map.items():
        out[col] = out[col].replace(list(markers), float("nan"))
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def count_query(df, expr, dropna_cols=None):
    """Count rows that satisfy a condition written as a string.

    Example: count_query(df, "RIVERSIDE == 1 and AGE <= 50", dropna_cols=["RIVERSIDE", "AGE"])
    dropna_cols: rows with missing values in these columns are ignored first.
    """
    d = df.dropna(subset=list(dropna_cols)) if dropna_cols else df
    return len(d.query(expr))


def count_in_values(df, col, values):
    """How many rows have df[col] equal to any of `values` (e.g. exactly 6, 7 or 8 highways)."""
    return int(pd.to_numeric(df[col], errors="coerce").isin(list(values)).sum())


def add_bins_column(df, col, new_col, bins, labels, right=False):
    """Add a category column by cutting a numeric column into ranges.

    right=False means each bin includes its left edge: [10, 20) -> 10 <= x < 20.
    Use float("-inf") and float("inf") for open ends.
    Example: bins=[-inf, 10, 20, 30, 40, inf], labels=[1, 2, 3, 4, 5]
    """
    out = df.copy()
    out[new_col] = pd.cut(out[col], bins=bins, labels=labels, right=right)
    return out


def most_frequent_value(df, col):
    """The value that appears most often in a column, and its count."""
    counts = df[col].value_counts()
    return counts.idxmax(), int(counts.max())


def split_features_target(df, target=None):
    """Split a DataFrame into features X and target y. With target=None, the last column is y."""
    if target is None:
        return df.iloc[:, :-1], df.iloc[:, -1]
    return df.drop(columns=[target]), df[target]


def split_train_test(df, target=None, test_size=0.3, random_state=0, **kwargs):
    """Separate X/y, then run train_test_split. Returns X_train, X_test, y_train, y_test."""
    X, y = split_features_target(df, target)
    return train_test_split(X, y, test_size=test_size, random_state=random_state, **kwargs)
