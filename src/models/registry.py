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
  rotate      (optional, with pca) False: keep imputation, log1p and standardisation but skip the
              rotation; the block becomes z_<col> columns (a control, see ctrl_rf)
  pick_tol    (optional) None: the fit with the lowest headline WAPE is the best. A number, e.g.
              0.01: among fits within that relative distance of the lowest WAPE, take the simplest
  simple_key  (needed with pick_tol) function params -> sort key; the smallest key is the simplest
"""
from itertools import product
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
import config


def build_rf(params, n_jobs):
    # max_samples=0.5 needs bootstrap (the default); it halves the time per tree
    return RandomForestRegressor(n_estimators=100, max_samples=0.5, criterion="squared_error",
                                 n_jobs=n_jobs, random_state=config.RANDOM_STATE, **params)


def build_dt(params, n_jobs):
    return DecisionTreeRegressor(criterion="squared_error", random_state=config.RANDOM_STATE, **params)


# Table order = registry order (rf, ctrl_rf, pca_rf, dt)
REGISTRY = {
    # The first full run (Nov 27) had its best at the smallest min_samples_leaf, 20,
    # so smaller leaves (5, 10) were added to the grid.
    # pick_tol: leaf 5 vs 10 differ by only 0.0011 WAPE, which is noise, so within 1% of the
    # best WAPE we prefer the smaller model: largest min_samples_leaf, then smallest max_features.
    "rf": {"encoding": "codes", "pca": False, "depends_on": None, "build": build_rf,
           "grid": {"max_features": [0.5, 1.0], "min_samples_leaf": [5, 10, 20, 100]},
           "pick_tol": 0.01,
           "simple_key": lambda p: (-p["min_samples_leaf"], p["max_features"])},
    # Control for pca_rf: same imputation, log1p and standardisation, no rotation. It separates
    # the cost of imputation from the cost of rotation. One fit, with rf's best params.
    "ctrl_rf": {"encoding": "codes", "pca": True, "rotate": False, "depends_on": "rf", "build": build_rf,
                "grid": {}},
    # pick_tol: K=5 and K=9 tie at val WAPE 0.1514, and we prefer the real reduction, so within 1%
    # of the best WAPE the smallest K wins.
    "pca_rf": {"encoding": "codes", "pca": True, "depends_on": "rf", "build": build_rf,
               "grid": {"K": [2, 3, 5, 9]},
               "pick_tol": 0.01, "simple_key": lambda p: p["K"]},
    # The first run's best was at the largest min_samples_leaf, 100, so larger leaves (200, 500) were added.
    "dt": {"encoding": "codes", "pca": False, "depends_on": None, "build": build_dt,
           "grid": {"max_depth": [8, 14, None], "min_samples_leaf": [20, 100, 200, 500]}},
}


def pick_best(fits, spec):
    """Choose the best fit. fits: list of dicts with "WAPE" (headline) and "params" (dict).

    Returns (picked, lowest). Without pick_tol, picked is the lowest-WAPE fit. With it, picked is the
    simplest fit (spec["simple_key"]) among those within pick_tol (relative) of the lowest WAPE.
    One function for both "best of this run" and "params inherited from the tuning log".
    """
    lowest = min(fits, key=lambda f: f["WAPE"])
    tol = spec.get("pick_tol")
    if tol is None:
        return lowest, lowest
    near = [f for f in fits if f["WAPE"] <= lowest["WAPE"] * (1 + tol)]
    return min(near, key=lambda f: spec["simple_key"](f["params"])), lowest


def grid_points(grid):
    """All combinations of a grid as a list of dicts, in a fixed order."""
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in product(*(grid[k] for k in keys))]
