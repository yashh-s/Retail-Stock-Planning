"""Model registry: one entry per model, read by train.py.

Not run directly. To add a model (DT, AdaBoost, HistGB, XGBoost, ...):
  1. write a build function  build_xxx(params, n_jobs) -> an unfitted scikit-learn-style estimator
  2. add one REGISTRY entry (below). Nothing in train.py changes.

Entry fields:
  encoding    default encoding for features.model_input: "codes", "onehot" or "category"
  grid        {param: [values]}; every combination is fitted. For a PCA model, "K" is the
              number of components and is NOT passed to the builder.
  build       function (params, n_jobs) -> estimator
  depends_on  None, or the name of a model whose best params are reused as fixed params
              (taken from this run, else from that model's tuning log)
  pca         True: the PCA block (config pca_cols) is replaced by K components before encoding
"""
from itertools import product
from sklearn.ensemble import RandomForestRegressor
import config


def build_rf(params, n_jobs):
    # max_samples=0.5 needs bootstrap (the default); it halves the time per tree
    return RandomForestRegressor(n_estimators=100, max_samples=0.5, criterion="squared_error",
                                 n_jobs=n_jobs, random_state=config.RANDOM_STATE, **params)


REGISTRY = {
    # The first full run (Nov 27) had its best at the smallest min_samples_leaf, 20,
    # so smaller leaves (5, 10) were added to the grid.
    "rf": {"encoding": "codes", "pca": False, "depends_on": None, "build": build_rf,
           "grid": {"max_features": [0.5, 1.0], "min_samples_leaf": [5, 10, 20, 100]}},
    "pca_rf": {"encoding": "codes", "pca": True, "depends_on": "rf", "build": build_rf,
               "grid": {"K": [2, 3, 5, 9]}},
}


def grid_points(grid):
    """All combinations of a grid as a list of dicts, in a fixed order."""
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in product(*(grid[k] for k in keys))]
