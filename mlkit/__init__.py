"""mlkit: small, readable helpers for common ML steps.

Usage in Colab:
    !pip install -q git+https://github.com/YOUR_USER/ml-practice.git
    import mlkit
    mlkit.INFO()       # cheat sheet; mlkit.INFO("pca") for one topic
    help(mlkit.eda)   # see every function with its description
"""
from . import info, eda, evaluation, modeling, models, pipelines, preprocessing, tuning, utils
from .eda import (
    add_bins_column, column_mean, count_at_least, count_in_values, count_missing,
    count_query, find_unknown_values, load_data, most_frequent_value, n_samples,
    replace_unknown_with_nan, split_features_target, split_train_test, top_n_mean,
)
from .evaluation import evaluate_classifier, evaluate_regressor
from .modeling import (
    coefficient_importance, first_component_variance, fit_and_score, grid_search,
    load_xy, pca_lasso_pipeline, pca_pipeline, polynomial_pipeline, rfe_eliminated,
    score, split,
)
from .models import MODEL_REGISTRY, get_model
from .pipelines import STEP_FACTORY, make_step, ordered_column_transformer, transform_report
from .preprocessing import (
    build_preprocessor, impute_missing, one_hot_encode, scale_features, split_data,
)
from .tuning import tune_model
from .utils import truncate
from .info import INFO

__version__ = "0.3.0"


def show(func):
    """Print the source code of any mlkit function so you can read and copy it."""
    import inspect
    print(inspect.getsource(func))
