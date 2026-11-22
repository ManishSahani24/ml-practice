# mlkit

Small, readable helpers for common ML steps: splitting, preprocessing, models, tuning, and evaluation. Use it for home practice so you can focus on the ideas instead of memorizing library calls.

## Install in Google Colab

Once the repo is on GitHub (replace `YOUR_USER`):

```python
!pip install -q git+https://github.com/YOUR_USER/ml-practice.git
```

## Quick example

```python
from sklearn.datasets import load_breast_cancer
from mlkit import split_data, scale_features, get_model, evaluate_classifier

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = split_data(X, y)
X_train, X_test = scale_features(X_train, X_test)

model = get_model("logistic_regression").fit(X_train, y_train)
print(evaluate_classifier(model, X_test, y_test))
```

Run `mk.INFO()` in Colab to see the cheat sheet, or `mk.INFO("pca")` for one topic. The same file is at **mlkit/CHEATSHEET.md**.

To read the code of any function in Colab: `mk.show(mk.count_query)`.

## What's inside

| Module | Functions |
|---|---|
| `preprocessing` | `split_data`, `impute_missing`, `scale_features`, `one_hot_encode`, `build_preprocessor` |
| `models` | `MODEL_REGISTRY`, `get_model` |
| `tuning` | `tune_model` (grid search with cross-validation) |
| `evaluation` | `evaluate_classifier`, `evaluate_regressor` |
| `eda` | `n_samples`, `column_mean`, `count_at_least`, `top_n_mean`, `find_unknown_values`, `count_missing`, `replace_unknown_with_nan`, `count_query`, `count_in_values`, `add_bins_column`, `most_frequent_value`, `split_train_test` |
| `pipelines` | `ordered_column_transformer`, `transform_report` |
| `modeling` | `load_xy`, `split`, `fit_and_score`, `score`, `coefficient_importance`, `grid_search`, `pca_lasso_pipeline`, `first_component_variance`, `polynomial_pipeline`, `rfe_eliminated` |
| `utils` | `truncate` |

Preprocessing functions always fit on the training data and only transform the test data, so test data doesn't leak into training.

## Run the tests locally

```bash
pip install -e .
pip install pytest
pytest -q tests
```

## Names of models

Run `get_model("typo")` to see every valid name. Examples: `linear_regression`, `logistic_regression`, `decision_tree_classifier`, `random_forest_regressor`, `gradient_boosting_classifier`, `knn_classifier`.
