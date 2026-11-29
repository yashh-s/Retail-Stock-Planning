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
  fit         (optional) hook fit(params, Xtr, ytr, Xva, yva, head, n_jobs, best_iter=None)
              -> (estimator, yhat, extra), for models that need the val rows while fitting (number
              of trees). head = headline mask on the val rows. extra: "best_iter" (number of trees
              kept), "device" (used), "predict_s" (time of the final val prediction). With best_iter
              given (train.py --reuse-log refitting a cell whose score is already logged) the hook
              fits exactly that many trees and does no search. Without a hook: build(...).fit + predict.
"""
import json
import time
import warnings
from itertools import product
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from pipeline.benchmark_m5 import config
from pipeline.data_prep import metrics   # Team A


def build_rf(params, n_jobs):
    # max_samples=0.5 needs bootstrap (the default); it halves the time per tree
    return RandomForestRegressor(n_estimators=100, max_samples=0.5, criterion="squared_error",
                                 n_jobs=n_jobs, random_state=config.RANDOM_STATE, **params)


def build_dt(params, n_jobs):
    return DecisionTreeRegressor(criterion="squared_error", random_state=config.RANDOM_STATE, **params)


def build_ada(params, n_jobs):
    p = dict(params)
    tree = DecisionTreeRegressor(max_depth=p.pop("max_depth"), min_samples_leaf=100)
    # AdaBoost passes its random_state on to each tree
    return AdaBoostRegressor(estimator=tree, n_estimators=50, loss="linear",
                             random_state=config.RANDOM_STATE, **p)


def build_hgb(params, n_jobs, max_iter=3000):
    # 3000 trees = the same cap as XGBoost. With 1000, the (absolute_error, 255) cell used all of them
    # and was cut off.
    # n_jobs is not used: HistGB uses all cores (OpenMP)
    return HistGradientBoostingRegressor(learning_rate=0.1, max_iter=max_iter, early_stopping=False,
                                         min_samples_leaf=100, categorical_features="from_dtype",
                                         random_state=config.RANDOM_STATE, **params)


HGB_MAX_CATS = 255          # HistGradientBoosting accepts at most 255 labels per category column


def hgb_big_cats(X):
    """Category columns with more labels than HistGB accepts (M5: item_id, 300 labels; Favorita: none)."""
    return [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)
            and len(X[c].cat.categories) > HGB_MAX_CATS]


def hgb_cats_to_codes(X):
    """Those columns as integer codes (an ordered number, like encoding="codes"); other columns unchanged.
    Module-level so a saved model (a pipeline with this step) can be unpickled."""
    X = X.copy()
    for c in hgb_big_cats(X):
        X[c] = X[c].cat.codes.astype("int32")
    return X


def fit_hgb(params, Xtr, ytr, Xva, yva, head, n_jobs, best_iter=None):
    """Fit 3000 trees, pick the number of trees with the lowest headline WAPE (staged_predict),
    then refit with exactly that many, so the saved model is the one that was scored.
    With best_iter given, skip the search and fit that many trees.
    A category column with more than 255 labels (M5's item_id) goes in as integer codes; the saved model is then
    a pipeline (codes step + HistGB) that takes the same input as before. Favorita has no such column: unchanged."""
    big = hgb_big_cats(Xtr)
    if big:
        print(f"hgb: {big} have more than {HGB_MAX_CATS} labels; passed as integer codes")
        Xtr, Xva = hgb_cats_to_codes(Xtr), hgb_cats_to_codes(Xva)
    if best_iter is None:
        full = build_hgb(params, n_jobs).fit(Xtr, ytr)
        Xh, yh = Xva[head], yva[head]
        wapes = [metrics.wape(yh, np.clip(p, 0, None)) for p in full.staged_predict(Xh)]
        best_iter = int(np.argmin(wapes)) + 1
        del full
    # Same random_state and no early stopping: the refit grows the same first best_iter trees
    est = build_hgb(params, n_jobs, max_iter=best_iter).fit(Xtr, ytr)
    t = time.time()
    yhat = est.predict(Xva)
    if big:                                       # the saved model converts the same columns itself
        est = make_pipeline(FunctionTransformer(hgb_cats_to_codes), est)
    return est, yhat, {"best_iter": best_iter, "device": "cpu", "predict_s": time.time() - t}


def xgb_used_device(est):
    # XGBoost silently falls back to CPU when no GPU is visible; ask the booster what it used
    return json.loads(est.get_booster().save_config())["learner"]["generic_param"]["device"]


_XGB_DEVICE = None


def xgb_device():
    """'cuda' if a tiny XGBoost fit really runs on the GPU, else 'cpu'. Checked once per run."""
    global _XGB_DEVICE
    if _XGB_DEVICE is None:
        _XGB_DEVICE = "cpu"
        try:
            import xgboost as xgb
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = xgb.XGBRegressor(n_estimators=2, tree_method="hist", device="cuda",
                                     random_state=config.RANDOM_STATE).fit(np.zeros((32, 2)), np.arange(32.0))
            if xgb_used_device(m).startswith("cuda"):
                _XGB_DEVICE = "cuda"
        except Exception:
            pass
        print(f"xgb device: {_XGB_DEVICE}")
    return _XGB_DEVICE


def fit_xgb(params, Xtr, ytr, Xva, yva, head, n_jobs, best_iter=None):
    """Up to 3000 trees, early stopping (100 rounds, MAE) on the val headline rows.
    With best_iter given: exactly that many trees, no early stopping (the same first trees)."""
    import xgboost as xgb
    fixed = {"n_estimators": best_iter} if best_iter else {"n_estimators": 3000, "early_stopping_rounds": 100}
    est = xgb.XGBRegressor(learning_rate=0.1, eval_metric="mae",
                           min_child_weight=100, subsample=0.8, colsample_bytree=0.8, reg_lambda=1,
                           enable_categorical=True, tree_method="hist", random_state=config.RANDOM_STATE,
                           n_jobs=n_jobs if n_jobs > 0 else None, device=xgb_device(), **fixed, **params)
    if best_iter:
        est.fit(Xtr, ytr, verbose=False)
        n_trees = best_iter
    else:
        est.fit(Xtr, ytr, eval_set=[(Xva[head], yva[head])], verbose=False)
        n_trees = est.best_iteration + 1
    t = time.time()
    yhat = est.predict(Xva, iteration_range=(0, n_trees))
    return est, yhat, {"best_iter": n_trees, "device": xgb_used_device(est), "predict_s": time.time() - t}


# Table order = registry order (rf, ctrl_rf, pca_rf, dt, ada, hgb, xgb, ctrl_xgb, pca_xgb)
REGISTRY = {
    # The first full run (Nov 27) had its best at the smallest min_samples_leaf, 20,
    # so smaller leaves (5, 10) were added to the grid.
    # pick_tol: leaf 5 vs 10 differ by only 0.0011 WAPE, which is noise, so within 1% of the
    # best WAPE we prefer the smaller model: largest min_samples_leaf, then smallest max_features.
    "rf": {"encoding": "codes", "pca": False, "depends_on": None, "build": build_rf,
           "grid": {"max_features": [0.3, 0.5, 1.0], "min_samples_leaf": [5, 10, 20, 100]},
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
    "ada": {"encoding": "codes", "pca": False, "depends_on": None, "build": build_ada,
            # Depth 6 was dropped (worse at every learning rate in the first pass; its 3 rows stay in the log).
            # The best of the second pass (depth 14, lr 0.1) sat at the top of the depth grid, so depths 18 and
            # None (unlimited) were added and depth 10 dropped; lr 0.5, 1.0, 1.5 were clearly worse (rows stay in the log).
            "grid": {"max_depth": [14, 18, None], "learning_rate": [0.05, 0.1]}},
    # hgb and xgb read pandas categories directly; the number of trees is chosen on the val headline rows
    "hgb": {"encoding": "category", "pca": False, "depends_on": None, "build": build_hgb, "fit": fit_hgb,
            "grid": {"loss": ["squared_error", "absolute_error"], "max_leaf_nodes": [31, 63, 127, 255, 511]}},
    "xgb": {"encoding": "category", "pca": False, "depends_on": None, "build": None, "fit": fit_xgb,
            "grid": {"objective": ["reg:squarederror", "reg:absoluteerror"], "max_depth": [6, 8, 10, 12, 14]}},
    # Control for pca_xgb: imputation, log1p and standardisation of the PCA block, no rotation. One fit
    # with xgb's best settings (from this run, else from the whole xgb grid in the tuning log).
    "ctrl_xgb": {"encoding": "category", "pca": True, "rotate": False, "depends_on": "xgb", "build": None,
                 "fit": fit_xgb, "grid": {}},
    # Same rule as pca_rf: within 1% of the best WAPE the smallest K wins.
    "pca_xgb": {"encoding": "category", "pca": True, "depends_on": "xgb", "build": None, "fit": fit_xgb,
                "grid": {"K": [2, 3, 5, 9]}, "pick_tol": 0.01, "simple_key": lambda p: p["K"]},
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
