"""Stock levels straight from XGBoost quantile models (instead of q = k * yhat).

With costs c_u:c_o, the stock that minimises NSC is the tau-quantile of demand, tau = c_u / (c_u + c_o).
So for each ratio we fit XGBoost with the quantile (pinball) loss at alpha = tau and stock q = prediction:
  alpha 0.50 <-> 1:1,   alpha 0.75 <-> 3:1,   alpha 0.90 <-> 9:1
Same settings, features, rows, categories, GPU and early stopping as the final xgb in registry.py
(only the objective changes): up to 3000 trees, early stopping after 100 rounds on the val headline
rows with the pinball loss at that alpha. max_depth in {10, 12, 14}; the best depth per alpha is the
one with the lowest val NSC at that alpha's ratio (ties: the smaller depth).

Run from the repo root:
  python -m pipeline.benchmark.stock_quantile [--dataset favorita_v1] [--n-jobs -1] [--quick] [--data-file PATH]
Input:   pipeline/datasets/favorita/features/favorita_features_v1.parquet (train and val rows only; test rows are never read)
Output (<prefix> from config.py; --quick adds "_quick" to every name):
  pipeline/datasets/favorita/results/<prefix>_stock_quantile.csv       one row per alpha: best depth, trees, NSC, coverage, fit_s
  pipeline/datasets/favorita/results/<prefix>_stock_quantile_log.csv   one row per fit, written right after it
  pipeline/datasets/favorita/preds/<prefix>_xgbq<50|75|90>_val.parquet best depth per alpha, same schema as the other preds
                                                  files (yhat = q = the quantile prediction, clipped at 0)
tuning_log.csv and results.csv are not touched. The console table also shows the xgb k-scan NSC at the
same ratio (from <prefix>_stock_kscan.csv, written by stock_kscan.py), for comparison.
"""
import argparse
import time
import numpy as np
import pandas as pd

from pipeline.benchmark import config
from pipeline.benchmark import train      # data loading helpers (load_table, pick_series): same rows as train.py
from pipeline.benchmark.registry import xgb_device, xgb_used_device
from pipeline.data_prep import features as F, metrics     # Team A

PREDS_DIR = config.PREDS_DIR
ALPHAS = {0.5: "1:1", 0.75: "3:1", 0.9: "9:1"}
DEPTHS = [10, 12, 14]
RATIO_COSTS = {"1:1": (1, 1), "3:1": (3, 1), "9:1": (9, 1)}


def make_quantile(alpha, depth, n_jobs, trees=None):
    """The quantile XGBoost of this script. trees=None: up to 3000 trees with early stopping (100 rounds)
    on an eval set given to fit(). trees=N: exactly N trees, no early stopping (final_test.py refits the
    chosen models this way: the same first N trees)."""
    import xgboost as xgb
    fixed = {"n_estimators": trees} if trees else {"n_estimators": 3000, "early_stopping_rounds": 100}
    # The final xgb's settings (registry.fit_xgb); only the objective and its eval metric differ
    return xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=alpha, eval_metric="quantile",
                            learning_rate=0.1, max_depth=depth,
                            min_child_weight=100, subsample=0.8, colsample_bytree=0.8, reg_lambda=1,
                            enable_categorical=True, tree_method="hist", random_state=config.RANDOM_STATE,
                            n_jobs=n_jobs if n_jobs > 0 else None, device=xgb_device(), **fixed)


def fit_quantile(alpha, depth, Xtr, ytr, Xva, yva, head, n_jobs):
    est = make_quantile(alpha, depth, n_jobs)
    t = time.time()
    est.fit(Xtr, ytr, eval_set=[(Xva[head], yva[head])], verbose=False)
    fit_s = time.time() - t
    trees = est.best_iteration + 1
    t = time.time()
    q = np.clip(est.predict(Xva, iteration_range=(0, trees)), 0, None)   # sales are never negative
    return q, trees, fit_s, time.time() - t, xgb_used_device(est)


def append(path, row):
    """Append one row; if the columns changed, rewrite the file with the union of columns."""
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
        cols = list(old.columns) + [c for c in new.columns if c not in old.columns]
        if cols != list(old.columns):
            old.reindex(columns=cols, fill_value="").to_csv(path, index=False)
        new.reindex(columns=cols).to_csv(path, mode="a", header=False, index=False)
    else:
        new.to_csv(path, index=False)


def kscan_lookup(prefix, sfx):
    path = config.OUT_DIR / f"{prefix}_stock_kscan{sfx}.csv"
    if not path.exists():
        print(f"note: {path.name} not found; run stock_kscan.py for the k-scan comparison")
        return None
    k = pd.read_csv(path)
    return k[k["model"] == "xgb"].set_index("ratio")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="favorita_v1")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--data-file", default=None)
    ap.add_argument("--depths", nargs="+", type=int, default=DEPTHS)
    ap.add_argument("--alphas", nargs="+", type=float, default=list(ALPHAS), choices=list(ALPHAS))
    args = ap.parse_args(argv)
    prefix, sfx = config.DATASETS[args.dataset]["prefix"], "_quick" if args.quick else ""
    log_path = config.OUT_DIR / f"{prefix}_stock_quantile_log{sfx}.csv"
    run_id = time.strftime("%Y%m%d_%H%M%S")
    if args.quick:
        print("*" * 70 + f"\n QUICK RUN: {train.QUICK_SERIES} series. Numbers are NOT reportable.\n" + "*" * 70)

    # Same rows and features as train.py: train/val valid rows, headline = val rows with lag_14
    df = train.load_table(args.dataset, args.data_file)
    if args.quick:
        df = train.pick_series(df)
    feat = config.feature_columns(df)
    tr, va = config.rows(df, "train"), config.rows(df, "val")
    ytr, yva = tr["y"].to_numpy(float), va["y"].to_numpy(float)
    head = va["lag_14"].notna().to_numpy()
    Xtr = F.model_input(tr, features=feat, encoding="category")
    Xva = F.model_input(va, features=feat, encoding="category")
    assert list(Xtr.columns) == list(Xva.columns), "train and val X have different columns"
    yh = yva[head]
    print(f"train rows {len(tr):,} | val valid rows {len(va):,} | headline rows {int(head.sum()):,} | "
          f"{len(feat)} features | fits: {len(args.alphas)} alphas x {len(args.depths)} depths")

    n_fits, done, spent, summary = len(args.alphas) * len(args.depths), 0, 0.0, []
    for alpha in args.alphas:
        ratio = ALPHAS[alpha]
        cu, co = RATIO_COSTS[ratio]
        best = None
        for depth in args.depths:
            q, trees, fit_s, pred_s, device = fit_quantile(alpha, depth, Xtr, ytr, Xva, yva, head, args.n_jobs)
            qh = q[head]
            row = {"run_id": run_id, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "dataset": args.dataset,
                   "alpha": alpha, "ratio": ratio, "max_depth": depth, "trees": trees,
                   "nsc": metrics.nsc(yh, qh, cu, co), "coverage": float(np.mean(yh <= qh)),
                   "coverage_w": float(np.sum(qh * (yh <= qh)) / np.sum(qh)),
                   "pinball": float(np.mean(np.maximum(alpha * (yh - qh), (alpha - 1) * (yh - qh)))),
                   "fit_s": round(fit_s, 2), "predict_s": round(pred_s, 2), "device": device,
                   "n_train_rows": len(tr), "rows_headline": int(head.sum()), "quick": args.quick}
            append(log_path, row)                     # written now, so a crash loses nothing
            done += 1
            spent += fit_s + pred_s
            eta = f", about {spent / done * (n_fits - done) / 60:.1f} min left" if done < n_fits else ""
            print(f"[{done}/{n_fits}] alpha {alpha} depth {depth}: NSC {ratio} {row['nsc']:.4f} coverage "
                  f"{row['coverage']:.3f} trees {trees} | {device} fit {fit_s:.0f}s{eta}")
            if best is None or row["nsc"] < best[0]["nsc"]:      # ties keep the smaller (earlier) depth
                best = (row, q)
            del q
        row, q = best
        name = f"xgbq{round(alpha * 100)}"
        pred = va[["series_id", "date", "y"]].assign(
            yhat=q, q=q, model=name, split="val", valid=va["valid"].to_numpy(), in_baseline=head)
        pred.to_parquet(PREDS_DIR / f"{prefix}_{name}_val{sfx}.parquet", index=False)
        summary.append({"alpha": alpha, "ratio": ratio, "best_depth": row["max_depth"], "trees": row["trees"],
                        "nsc": row["nsc"], "coverage": row["coverage"], "coverage_w": row["coverage_w"],
                        "fit_s": row["fit_s"]})
        print(f"saved {name}: best depth {row['max_depth']}, {PREDS_DIR / f'{prefix}_{name}_val{sfx}.parquet'}")

    summary = pd.DataFrame(summary)
    summary.to_csv(config.OUT_DIR / f"{prefix}_stock_quantile{sfx}.csv", index=False)

    show = summary.copy()
    ks = kscan_lookup(prefix, sfx)
    if ks is not None:
        show["kscan_xgb_best_k"] = show["ratio"].map(ks["best_k"])
        show["kscan_xgb_nsc"] = show["ratio"].map(ks["nsc_at_best_k"])
        show["kscan_xgb_nsc_k1"] = show["ratio"].map(ks["nsc_at_k1"])
    print("\nQuantile XGBoost stock (q = prediction) vs the xgb k-scan, val headline rows")
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}", na_rep="-"))
    if args.quick:
        print("\nQUICK RUN: these numbers are not reportable.")


if __name__ == "__main__":
    main()
