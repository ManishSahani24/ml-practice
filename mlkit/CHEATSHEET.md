# mlkit cheat sheet

Each entry has a short description and the code below it. To read any function's full code in Colab, run `mk.show(mk.function_name)`.

## Setup

**Install and import.** Run once per Colab session.
```python
!pip install -q git+https://github.com/YOUR_USER/ml-practice.git
import numpy as np
import mlkit as mk
```

**Open this cheat sheet in Colab.** Shows everything, or only the entries that match a word.
```python
mk.INFO()          # full cheat sheet
mk.INFO("pca")     # only entries about PCA
mk.INFO("missing") # only entries about missing values
```

**Answer to 3 decimals without rounding.** Cuts extra digits instead of rounding (0.12399 becomes 0.123).
```python
mk.truncate(value, 3)
```

---

## Part A: Data exploration

**Load the data.** Add `index_col=0` only if the file has an index column.
```python
df = mk.load_data("data.csv")
```

**Number of samples.** Counts the rows.
```python
mk.n_samples(df)
```

**Average of a column.** Missing values are skipped.
```python
mk.column_mean(df, "PRICE")
```

**Count rows with a value at least X.** For example, houses with 5 or more rooms.
```python
mk.count_at_least(df, "RM", 5)
```

**Average of the top N values.** For example, the 10 most expensive houses.
```python
mk.top_n_mean(df, "PRICE", n=10)
```

**Find what "unknown" looks like in a column.** Lists entries that aren't numbers (like `?`) with their counts. Run this before counting missing values.
```python
mk.find_unknown_values(df, "RM")
```

**Count missing or unknown values.** Counts NaN plus any markers you pass.
```python
mk.count_missing(df, "RM", unknown_values=["?"])
```

**Replace unknown markers with NaN.** Also turns those columns into numbers.
```python
df = mk.replace_unknown_with_nan(df, {"RM": ["?"], "AGE": ["?"], "RIVERSIDE": ["?"]})
```

**Count rows matching several conditions.** Write the condition as a string. `dropna_cols` ignores rows with missing values in those columns first.
```python
mk.count_query(df, "RIVERSIDE == 1 and AGE <= 50", dropna_cols=["RIVERSIDE", "AGE"])
```

**Count rows equal to any value in a list.** For example, exactly 6, 7 or 8 highways.
```python
mk.count_in_values(df, "HIGHWAYCOUNT", [6, 7, 8])
```

**Create a category column from ranges.** `right=False` makes each range include its lower edge, so `[10, 20)` means 10 <= x < 20.
```python
inf = float("inf")
df = mk.add_bins_column(df, "PRICE", "CATEGORY",
                        bins=[-inf, 10, 20, 30, 40, inf], labels=[1, 2, 3, 4, 5])
```

**Most common value in a column.** Returns the value and its count.
```python
mk.most_frequent_value(df, "CATEGORY")
```

---

## Part B: Preprocessing

**Train/test split by target name.** Separates X and y, then splits. Leave `target=None` to use the last column.
```python
X_train, X_test, y_train, y_test = mk.split_train_test(
    df, target="PRICE", test_size=0.3, random_state=0)
len(X_train)   # number of training samples
```

**Drop a column.** Use this before preprocessing if a column (like CATEGORY) must not be a feature.
```python
X_train = X_train.drop(columns=["CATEGORY"])
X_test = X_test.drop(columns=["CATEGORY"])
```

**Preprocess each column in a fixed order.** Each column gets its own transformer, so the output columns follow the list order exactly. Steps for one column run left to right.

Step names: `minmax`, `standard`, `onehot`, `impute_mean`, `impute_median`, `impute_most_frequent`.
```python
spec = [
    ("CRIM", ["minmax"]),
    ("ZN", ["minmax"]),
    ("INDUS", ["standard"]),
    ("POLINDEX", ["minmax"]),
    ("RM", ["impute_median", "minmax"]),
    ("AGE", ["impute_mean", "minmax"]),
    ("RIVERSIDE", ["impute_most_frequent", "onehot"]),
    # ... add the remaining columns in the order the question gives
]
ct = mk.ordered_column_transformer(spec)
```

**Number of features and mean of transformed test data.** Fits on train, transforms both sets. `test_mean` is the mean of every value in the transformed test matrix.
```python
rep = mk.transform_report(ct, X_train, X_test)
rep["n_features"]
rep["test_mean"]
```

---

## Part C: Model building

**Load data where the last column is the target.**
```python
X, y = mk.load_xy("data.csv")
```

**Train/test split.**
```python
X_train, X_test, y_train, y_test = mk.split(X, y, test_size=0.3, random_state=42)
```

**Train a model and get its test score.** Metrics: `"r2"`, `"mae"`, `"mse"`, `"rmse"`.
```python
from sklearn.linear_model import Ridge
model, r2 = mk.fit_and_score(Ridge(alpha=10, solver="saga", tol=1e-4, random_state=42),
                             X_train, y_train, X_test, y_test, metric="r2")
```

**Most and least important feature.** Ranks features by the absolute size of their coefficients, ignoring the intercept. Indexes start from 0.
```python
imp = mk.coefficient_importance(model)
imp["most_important_index"], imp["least_important_index"]
imp["table"]   # full ranking
```

**Grid search for hyperparameters.** Returns the fitted search.
```python
from sklearn.linear_model import SGDRegressor
search = mk.grid_search(
    SGDRegressor(random_state=42),
    {"penalty": ["l1", "l2"],
     "alpha": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
     "tol": [1e-4, 1e-3, 1e-2, 1e-1]},
    X_train, y_train, cv=5, scoring="neg_mean_absolute_error")
search.best_params_["penalty"]
mk.score(search, X_test, y_test, metric="mae")   # uses the best model
```

**PCA followed by Lasso, with grid search.** In pipelines, parameter names are `<step>__<param>`.
```python
search = mk.grid_search(
    mk.pca_lasso_pipeline(),
    {"pca__n_components": [0.9, 0.95], "lasso__alpha": [10, 1, 0.01, 0.001]},
    X_train, y_train, cv=5, scoring="neg_mean_absolute_error", n_jobs=-1)
mk.score(search, X_test, y_test, metric="r2")
```

**Variance explained by the first principal component.** Returns the eigenvalue (`explained_variance_`) and the ratio (`explained_variance_ratio_`).
```python
eigenvalue, ratio = mk.first_component_variance(search)
```

**Polynomial features followed by a model.**
```python
from sklearn.linear_model import Lasso
pipe = mk.polynomial_pipeline(Lasso(alpha=1, warm_start=True, random_state=0),
                              degree=2, interaction_only=False)
pipe, r2 = mk.fit_and_score(pipe, X_train, y_train, X_test, y_test)
```

**Recursive feature elimination.** Returns the names (or indexes) of the removed features.
```python
from sklearn.linear_model import LinearRegression
removed, rfe = mk.rfe_eliminated(LinearRegression(), X_train, y_train, n_eliminate=1)
```

---

## Notes for students

- Always fit transformers and models on the training data only, then transform or score the test data.
- Use the exact `random_state`, `test_size`, and parameter values the question gives, or your answer will differ.
- If a question doesn't name the estimator for RFE, use the one from the same section and check with your instructor.
