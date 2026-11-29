"""Check that a final_models folder meets the app contract.

Run from the repo root:
  python -m pipeline.benchmark_m5.check_app_files final_models/favorita
  python -m pipeline.benchmark_m5.check_app_files final_models/favorita/_dryrun

Checks (all problems are collected and listed; exit code 1 if there is any):
  1. every contract file exists, with the expected columns and dtypes
  2. the keys (series_id, date) are the same rows, in the same order, in features_test.parquet,
     model_test_yhat.parquet and policy_test_preds.parquet; series_meta.csv covers every series
  3. row counts agree with split_summary.json and manifest.json (valid test rows, headline rows, series, dates)
  4. xgb.joblib loads with a plain joblib.load (no compat loader), as it will in the app; the live check of final_test.py
     is run again on it (xgb.joblib alone vs the saved yhat, 100 random rows, seed 42)
  5. the size of every file; a warning when a tracked file is over 50 MB or the tracked total is over 100 MB
Nothing is written. Never reads the test data, only the files of the folder.
"""
import argparse
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from pipeline.benchmark_m5 import config, final_test as FT
from pipeline.benchmark_m5.compat_load import OLD_NAMES      # only the list of old module names; the compat LOADER is not used here
from pipeline.benchmark_m5.stock_kscan import RATIOS

BUNDLE_KEYS = ["estimator", "encoding", "features", "columns", "params", "best_iter", "cat_levels"]
SERIES_META_COLS = ["series_id", "store_nbr", "family", "city", "type", "cluster"]   # Favorita; other datasets: config meta_cols
POLICY_COLS = ["series_id", "date", "y", "yhat", "q_1to1", "q_3to1", "q_9to1", "in_baseline"]
K_TABLE_COLS = ["model", "ratio", "tau", "k", "edge", "val_nsc_at_k1", "val_nsc_at_best_k"]
SPLIT_KEYS = ["T", "n_test", "n_val", "train_start", "train_end", "val_start", "val_end", "test_start", "test_end",
              "rows_by_split", "n_series", "excluded_series", "n_series_excluded"]
MANIFEST_KEYS = ["mode", "timestamp", "git", "versions", "random_state", "gate", "live_check", "rows", "models", "k", "policy"]


def run(folder):
    folder = Path(folder)
    bad = []

    def problem(msg):
        bad.append(msg)

    def read(name, reader, **kw):
        p = folder / name
        if not p.exists():
            problem(f"missing file: {name}")
            return None
        try:
            return reader(p, **kw)
        except Exception as e:                         # a corrupt file is a problem, not a crash
            problem(f"{name}: cannot be read ({type(e).__name__}: {e})")
            return None

    def cols(df, name, expected):
        if df is not None and list(df.columns) != list(expected):
            problem(f"{name}: columns {list(df.columns)[:8]}{'...' if len(df.columns) > 8 else ''} != expected "
                    f"{list(expected)[:8]}{'...' if len(expected) > 8 else ''}")
            return False
        return df is not None

    # xgb.joblib is loaded with a plain joblib.load below (no compat loader): what the app will do. Any alias of an
    # old module name in this process would let a file with old names load anyway, so make sure there is none.
    alias = sorted(OLD_NAMES & set(sys.modules))
    if alias:
        problem(f"this process has old top-level module names imported ({alias}); a plain load would not prove anything")
    manifest = read("manifest.json", lambda p: json.loads(p.read_text()))
    split = read("split_summary.json", lambda p: json.loads(p.read_text()))
    bundle = read("xgb.joblib", joblib.load)
    X = read("features_test.parquet", pd.read_parquet)
    Y = read("model_test_yhat.parquet", pd.read_parquet)
    P = read("policy_test_preds.parquet", pd.read_parquet)
    SM = read("series_meta.csv", pd.read_csv, dtype=str)
    SC = read("test_scores.csv", pd.read_csv)
    KT = read("k_table.csv", pd.read_csv)
    KC = read("k_curves.csv", pd.read_csv)
    RS = read("results.csv", pd.read_csv)

    if manifest is not None:
        miss = [k for k in MANIFEST_KEYS if k not in manifest]
        if miss:
            problem(f"manifest.json: missing keys {miss}")
    if split is not None:
        miss = [k for k in SPLIT_KEYS if k not in split]
        if miss:
            problem(f"split_summary.json: missing keys {miss}")
    models = list(manifest["models"]) if manifest and "models" in manifest else []
    mode = (manifest or {}).get("mode", "")
    real = mode == "test"
    lock = (folder / ".test_done").exists()
    if real and not lock:
        problem("the manifest says this is the real test run but .test_done is missing")
    if not real and lock:
        problem(".test_done exists in a folder that is not a real test run")

    # ---- bundle ----
    feats = []
    if bundle is not None:
        miss = [k for k in BUNDLE_KEYS if k not in bundle]
        if miss:
            problem(f"xgb.joblib: missing bundle keys {miss}")
        feats = list(bundle.get("features", []))
        if list(bundle.get("columns", [])) != feats:
            problem("xgb.joblib: columns != features (xgb has no PCA step)")
        if not isinstance(bundle.get("best_iter"), (int, np.integer)) or bundle.get("best_iter", 0) < 1:
            problem(f"xgb.joblib: best_iter {bundle.get('best_iter')!r} is not a positive integer")
        est = bundle.get("estimator")
        if hasattr(est, "get_booster") and (est.get_params().get("device") != "cpu" or FT.xgb_used_device(est) != "cpu"):
            problem(f"xgb.joblib: device is {est.get_params().get('device')!r} (booster {FT.xgb_used_device(est)!r}), expected cpu")
        if bundle.get("encoding") != "category":
            problem(f"xgb.joblib: encoding {bundle.get('encoding')!r}, expected 'category'")

    # ---- features_test ----
    if cols(X, "features_test.parquet", ["series_id", "date"] + feats) and feats:
        if not np.issubdtype(X["date"].dtype, np.datetime64):
            problem(f"features_test.parquet: date is {X['date'].dtype}, expected datetime64")
        levels = bundle.get("cat_levels", {})
        for c in feats:
            if c in levels:
                if str(X[c].dtype) != "category":
                    problem(f"features_test.parquet: {c} is {X[c].dtype}, expected category")
                elif list(X[c].cat.categories) != list(levels[c]):
                    problem(f"features_test.parquet: levels of {c} differ from the bundle's cat_levels")
            elif not pd.api.types.is_numeric_dtype(X[c]):
                problem(f"features_test.parquet: {c} is {X[c].dtype}, expected numeric")
        if X.duplicated(["series_id", "date"]).any():
            problem("features_test.parquet: duplicated (series_id, date) rows")

    # ---- model_test_yhat ----
    base = FT.BASELINES
    if cols(Y, "model_test_yhat.parquet", ["series_id", "date"] + models + base):
        if not np.issubdtype(Y["date"].dtype, np.datetime64):
            problem(f"model_test_yhat.parquet: date is {Y['date'].dtype}, expected datetime64")
        wrong = [c for c in Y.columns[2:] if Y[c].dtype != np.float32]
        if wrong:
            problem(f"model_test_yhat.parquet: not float32: {wrong}")

    # ---- policy ----
    if cols(P, "policy_test_preds.parquet", POLICY_COLS):
        if P["in_baseline"].dtype != bool:
            problem(f"policy_test_preds.parquet: in_baseline is {P['in_baseline'].dtype}, expected bool")
        if not pd.api.types.is_numeric_dtype(P["y"]) or not pd.api.types.is_numeric_dtype(P["yhat"]):
            problem("policy_test_preds.parquet: y/yhat are not numeric")

    # ---- series_meta ----
    ds = (manifest or {}).get("dataset")
    meta_cols = config.DATASETS[ds]["meta_cols"] if ds in config.DATASETS else SERIES_META_COLS
    if cols(SM, "series_meta.csv", meta_cols):
        if SM["series_id"].duplicated().any():
            problem("series_meta.csv: duplicated series_id")
        if SM.isna().any().any():
            problem("series_meta.csv: empty cells")

    # ---- scores, k files, results, importance ----
    if cols(SC, "test_scores.csv", FT.SCORE_COLS):
        ab = set(SC[SC["method"].isin(["A", "B"])]["ratio"])
        if ab != set(RATIOS):
            problem(f"test_scores.csv: A/B ratios {sorted(ab)} != {sorted(RATIOS)}")
        if set(SC[SC["method"] == "C"]["ratio"]) != set(FT.ALPHAS.values()):
            problem("test_scores.csv: C rows are not at the quantile models' ratios")
        if set(SC["model"]) - set(models) - set(base) - {q for q in FT.QUANT.values()} - {"policy"}:
            problem("test_scores.csv: unknown model names")
        if (SC["model"] == "policy").sum() != len(FT.POLICY):
            problem(f"test_scores.csv: expected {len(FT.POLICY)} policy rows, found {(SC['model'] == 'policy').sum()}")
    if cols(KT, "k_table.csv", K_TABLE_COLS):
        want = {(m, r) for m in models + base for r in RATIOS}
        have = set(zip(KT["model"], KT["ratio"]))
        if want != have:
            problem(f"k_table.csv: (model, ratio) rows differ from models x 6 ratios (missing {len(want - have)}, extra {len(have - want)})")
    if cols(KC, "k_curves.csv", ["model", "ratio", "k", "nsc"]):
        if set(KC["ratio"]) != set(RATIOS):
            problem("k_curves.csv: ratios differ from the six scanned ratios")
    if RS is not None and not {"model", "params", "WAPE"} <= set(RS.columns):
        problem("results.csv: needs the columns model, params, WAPE")
    imp_dir = folder / "importance"
    imp_files = sorted(imp_dir.glob("*.csv")) if imp_dir.is_dir() else []
    if not imp_files:
        problem("importance/: no files")
    for f in imp_files:
        d = pd.read_csv(f)
        if list(d.columns) != ["feature", "importance"]:
            problem(f"importance/{f.name}: columns {list(d.columns)}")
        if f.stem not in models:
            problem(f"importance/{f.name}: not a model of the manifest")

    # ---- keys across files ----
    if X is not None and Y is not None and P is not None:
        ks = [(n, d["series_id"].astype(str).to_numpy(), d["date"].to_numpy()) for n, d in
              [("features_test", X), ("model_test_yhat", Y), ("policy_test_preds", P)]]
        for n, s, d in ks[1:]:
            if len(s) != len(ks[0][1]) or not (s == ks[0][1]).all() or not (d == ks[0][2]).all():
                problem(f"keys: {n} is not the same (series_id, date) rows in the same order as features_test")
    if X is not None and SM is not None and set(X["series_id"].astype(str)) - set(SM["series_id"]):
        problem("series_meta.csv: does not cover every series_id of features_test.parquet")

    # ---- row counts ----
    n_eval = None
    if X is not None:
        n_eval = len(X)
        head = int(X["lag_14"].notna().sum()) if "lag_14" in X.columns else None
        if manifest and "rows" in manifest:
            r = manifest["rows"]
            if r.get("eval") != n_eval:
                problem(f"rows: features_test has {n_eval:,} rows, manifest says {r.get('eval'):,}")
            if head is not None and r.get("eval_headline") != head:
                problem(f"rows: {head:,} headline rows (lag_14 present), manifest says {r.get('eval_headline'):,}")
            if Y is not None and base[0] in Y.columns and int(Y[base[0]].notna().sum()) != r.get("eval_headline"):
                problem(f"rows: {int(Y[base[0]].notna().sum()):,} baseline predictions, manifest headline n is {r.get('eval_headline'):,}")
            if SC is not None and set(SC["n_rows"]) != {r.get("eval_headline")}:
                problem(f"rows: test_scores.csv n_rows {sorted(set(SC['n_rows']))} != headline n {r.get('eval_headline')}")
        if split and "rows_by_split" in split:
            if real and n_eval != split["rows_by_split"]["test"]["valid"]:
                problem(f"rows: {n_eval:,} rows, split_summary has {split['rows_by_split']['test']['valid']:,} valid test rows")
            if not real and n_eval > split["rows_by_split"]["val"]["valid"]:
                problem("rows: more rows than valid val rows in split_summary")
            lo, hi = (split["test_start"], split["test_end"]) if real else (split["val_start"], split["val_end"])
            if X["date"].min() < pd.Timestamp(lo) or X["date"].max() > pd.Timestamp(hi):
                problem(f"dates: {X['date'].min().date()}..{X['date'].max().date()} outside {lo}..{hi}")
            if X["series_id"].nunique() > split["n_series"]:
                problem(f"series: {X['series_id'].nunique()} series in features_test, split_summary has {split['n_series']}")
            if SM is not None and len(SM) > split["n_series"]:
                problem(f"series: series_meta has {len(SM)} series, split_summary has {split['n_series']}")
    if manifest and bundle is not None and "models" in manifest and "xgb" in manifest["models"]:
        if manifest["models"]["xgb"].get("best_iter") != int(bundle.get("best_iter", -1)):
            problem("xgb.joblib best_iter differs from the manifest")

    # ---- live check ----
    live = None
    if not bad:
        try:
            live = FT.live_check(folder)
        except SystemExit as e:
            problem(str(e))
    else:
        print("(live check skipped: fix the problems above first)")

    # ---- sizes ----
    files = {str(p.relative_to(folder)): p.stat().st_size for p in sorted(folder.rglob("*")) if p.is_file()
             and "_dryrun" not in p.relative_to(folder).parts}
    print(f"\nFolder: {folder}  (mode: {mode or 'unknown'})")
    print(f"{'file':40s} {'MB':>8s}")
    total, warns = FT.size_warnings(files)
    for k, v in files.items():
        print(f"{k:40s} {v / 1e6:8.2f}{'   (git ignores it)' if FT.git_ignored(k) else ''}")
    print(f"{'total in git':40s} {total / 1e6:8.2f}   (all files: {sum(files.values()) / 1e6:.2f} MB)")
    for w in warns:
        print("WARNING:", w)

    print()
    if live:
        print(f"live check: xgb.joblib alone reproduces the saved yhat of {live['rows']} random rows (seed {live['seed']}), "
              f"max |diff| {live['max_abs_diff']:.2e} < {live['tolerance']:g}")
    if bad:
        print(f"{len(bad)} PROBLEM(S):")
        for b in bad:
            print("  -", b)
        return 1
    n_series = X["series_id"].nunique() if X is not None else "?"
    print(f"OK: contract met ({n_eval:,} rows, {n_series} series, {len(models)} models + {len(base)} baselines)")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="Check a final_models folder against the app contract.")
    ap.add_argument("folder", help="e.g. final_models/favorita or final_models/favorita/_dryrun")
    args = ap.parse_args(argv)
    if not Path(args.folder).is_dir():
        raise SystemExit(f"{args.folder} is not a folder")
    sys.exit(run(args.folder))


if __name__ == "__main__":
    main()
