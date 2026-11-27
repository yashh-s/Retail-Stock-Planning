"""Benchmark models on one feature table: tune on the val split, keep the best of each model.

Run from anywhere:
  python src/models/train.py --dataset favorita_v1 --models rf pca_rf
        [--quick] [--encoding codes|onehot] [--n-jobs -1] [--data-file PATH]

Input:   data/features/favorita_features_v1.parquet (only train and val rows are read)
Best fit: lowest headline WAPE, except models with pick_tol in registry.py (rf): the simplest fit
         within that relative distance of the lowest WAPE.
Rows:    train = split=="train" & valid, val = split=="val" & valid. Test rows are never loaded.
Headline scoring rows: val rows whose lag_14 is present (the rows Team A's baselines use).
         WAPE, MAE, RMSE, NSC at 1:1, 3:1, 9:1 (q = yhat) are computed on them;
         WAPE_all is WAPE on all valid val rows.

Output (<prefix> from config.py; with --quick every file name gets a "_quick" suffix):
  report/bench/<prefix>_tuning_log.csv        one row per fit, written right after the fit
  report/bench/<prefix>_results.csv           one row per model (best by headline WAPE); a rerun replaces its rows
Names:   with --encoding different from the model's registry default, the model is called <name>_<encoding>
         (e.g. rf_onehot) in every output, so an ablation never overwrites the default run.
  report/bench/<prefix>_<model>_importance.csv  feature_importances_ of the best model
  preds/<prefix>_<model>_val.parquet          all valid val rows (+ in_baseline flag)
  models/<prefix>_<model>.joblib              estimator, PCA transformer, encoding, features, params

Time columns: fit_s = estimator fit (+ PCA fit and train transform); predict_s = val transform + predict.
Encoding of the table itself (features.model_input) is not timed.
"""
import argparse
import json
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

import config
import features as F                      # Team A (src/ is on sys.path via config)
import metrics
from pca_block import PCAFeatures
from registry import REGISTRY, grid_points, pick_best

PREDS_DIR = config.ROOT / "preds"
MODELS_DIR = config.ROOT / "models"
# Row counts to expect for favorita_v1 (train valid, val valid, val valid with lag_14)
EXPECTED = {"favorita_v1": {"train": 1_703_985, "val": 259_599, "headline": 255_453}}
QUICK_SERIES = 150

NSC_RATIOS = {"NSC_1to1": (1, 1), "NSC_3to1": (3, 1), "NSC_9to1": (9, 1)}
METRIC_COLS = ["WAPE", "MAE", "RMSE", "NSC_1to1", "NSC_3to1", "NSC_9to1", "WAPE_all"]
LOG_COLS = (["run_id", "timestamp", "dataset", "model", "encoding", "K", "params"] + METRIC_COLS +
            ["fit_s", "predict_s", "n_train_rows", "n_features", "rows_headline", "rows_val", "quick",
             "n_leaves", "tree_depth"])


# ---------- data ----------
def load_table(name, data_file):
    # Filter while reading: test rows never enter memory
    filters = [("split", "in", ["train", "val"])]
    if data_file:
        df = pd.read_parquet(Path(data_file), filters=filters)
        print(f"loaded {data_file}: {df.shape[0]:,} rows x {df.shape[1]} columns")
    else:
        df = config.load(name, filters=filters)
    assert set(df["split"].astype(str).unique()) <= {"train", "val"}, "a test row was loaded"
    for c in F.ID_COLS:
        if c in df.columns and str(df[c].dtype) != "category":
            raise SystemExit(f"column {c} is {df[c].dtype}, expected 'category'. Use pandas 2.x "
                             "(requirements.txt); on pandas 3 prepare.py's category conversion is skipped")
    return df


def pick_series(df):
    # Whole series (all their days), so lags and splits stay intact
    ids = pd.Series(df["series_id"].unique()).sort_values().to_numpy()
    rng = np.random.default_rng(config.RANDOM_STATE)
    chosen = rng.choice(ids, size=min(QUICK_SERIES, len(ids)), replace=False)
    return df[df["series_id"].isin(chosen)].reset_index(drop=True)


# ---------- scoring ----------
def evaluate(y, yhat, head):
    # q = yhat for now; metrics.py does the maths
    out = {"WAPE": metrics.wape(y[head], yhat[head]), "MAE": metrics.mae(y[head], yhat[head]),
           "RMSE": metrics.rmse(y[head], yhat[head])}
    for k, (cu, co) in NSC_RATIOS.items():
        out[k] = metrics.nsc(y[head], yhat[head], cu, co)
    out["WAPE_all"] = metrics.wape(y, yhat)
    return out


# ---------- tuning log / results ----------
def append_log(path, row):
    """Append one fit. If the file's columns differ from the row's, the file is first rewritten
    with the union of columns (old rows blank for new ones), so new log columns never stop a run."""
    new = pd.DataFrame([row])
    if not path.exists():
        cols = LOG_COLS + [c for c in new.columns if c not in LOG_COLS]
        new.reindex(columns=cols).to_csv(path, index=False)
        return
    old = pd.read_csv(path, dtype=str, keep_default_na=False)       # as text: values are not reformatted
    cols = list(old.columns) + [c for c in new.columns if c not in old.columns]
    if cols != list(old.columns):
        tmp = path.with_name(path.name + ".tmp")                     # temp file, so a crash keeps the old log
        old.reindex(columns=cols, fill_value="").to_csv(tmp, index=False)
        tmp.replace(path)
    new.reindex(columns=cols).to_csv(path, mode="a", header=False, index=False)


def describe(fit):
    return f"{json.dumps(fit['params'], sort_keys=True)} WAPE {fit['WAPE']:.4f}"


def run_name(name, enc):
    """Output name of a model: plain, or name_enc when the encoding is not its registry default,
    so an encoding ablation never overwrites the default run."""
    return name if enc == REGISTRY[name]["encoding"] else f"{name}_{enc}"


def inherited_params(dep, enc, best, log_path):
    """Best params of the model this one depends on, run with the SAME encoding:
    this run first, else the tuning log."""
    dep_name = run_name(dep, enc)
    if dep_name in best:
        return dict(best[dep_name]["params"])
    if log_path.exists():
        log = pd.read_csv(log_path)
        log = log[(log["model"] == dep_name) & (log["encoding"] == enc)]
        if len(log):
            log = log[log["run_id"] == log["run_id"].max()]        # latest run of that model
            fits = [{"WAPE": w, "params": json.loads(p)} for w, p in zip(log["WAPE"], log["params"])]
            picked, lowest = pick_best(fits, REGISTRY[dep])
            if picked is not lowest:
                print(f"inherited '{dep_name}' params from the log: {describe(picked)}; lowest WAPE was {describe(lowest)}")
            return picked["params"]
    raise SystemExit(f"this model needs the best '{dep_name}' params, but it was not run now and "
                     f"{log_path.name} has no '{dep_name}' rows with encoding '{enc}'. "
                     f"Run it first: --models {dep}" + (f" --encoding {enc}" if enc != REGISTRY[dep]["encoding"] else ""))


def update_results(path, row):
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        # Drop empty frames and all-NA columns first: concat of those raises a FutureWarning
        parts = [d.dropna(axis=1, how="all") for d in (old[old["model"] != row["model"]], new)]
        new = pd.concat([d for d in parts if len(d)], ignore_index=True)
    new.to_csv(path, index=False)


# ---------- one fit ----------
def prepare(spec, enc, feat, train, val, K):
    """Return (Xtr, Xva, pca, seconds spent fitting PCA). PCA is fitted on TRAIN rows only."""
    t = time.time()
    pca = None
    if spec["pca"]:
        pca = PCAFeatures(PCA_COLS, n_components=K, log1p=True, rotate=spec.get("rotate", True)).fit(train[feat])
        tr, va = pca.transform(train[feat]), pca.transform(val[feat])
        cols = list(tr.columns)
    else:
        tr, va, cols = train, val, feat
    pca_s = time.time() - t
    Xtr, Xva = F.model_input(tr, features=cols, encoding=enc), F.model_input(va, features=cols, encoding=enc)
    assert list(Xtr.columns) == list(Xva.columns), "train and val X have different columns"
    return Xtr, Xva, pca, pca_s


def fit_pred(spec, est_params, Xtr, ytr, Xva, n_jobs):
    est = spec["build"](est_params, n_jobs)
    t = time.time()
    est.fit(Xtr, ytr)
    fit_s = time.time() - t
    t = time.time()
    yhat = np.clip(est.predict(Xva), 0, None)          # sales are never negative
    return est, yhat, fit_s, time.time() - t


def main(argv=None):
    global PCA_COLS
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="favorita_v1")
    ap.add_argument("--models", nargs="+", required=True, choices=list(REGISTRY))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--encoding", choices=["codes", "onehot"], default=None,
                    help="default: the model's encoding in registry.py (codes)")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--data-file", default=None)
    args = ap.parse_args(argv)

    cfg = config.DATASETS[args.dataset]
    prefix, sfx = cfg["prefix"], "_quick" if args.quick else ""
    PCA_COLS = cfg["pca_cols"]
    if any(REGISTRY[m]["pca"] for m in args.models) and not PCA_COLS:
        raise SystemExit(f"{args.dataset} has no pca_cols in config.py; PCA models cannot run on it")
    if args.encoding == "onehot" and not cfg["onehot_ok"]:
        raise SystemExit(f"{args.dataset}: onehot_ok is False in config.py")
    # A model runs after the model it depends on
    order = sorted(args.models, key=lambda m: REGISTRY[m]["depends_on"] in args.models)
    log_path = config.OUT_DIR / f"{prefix}_tuning_log{sfx}.csv"
    res_path = config.OUT_DIR / f"{prefix}_results{sfx}.csv"
    PREDS_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    run_id = time.strftime("%Y%m%d_%H%M%S")
    if args.quick:
        print("*" * 70 + f"\n QUICK RUN: {QUICK_SERIES} series. Numbers are NOT reportable.\n" + "*" * 70)

    df = load_table(args.dataset, args.data_file)
    if args.quick:
        df = pick_series(df)
        print(f"quick: kept {df['series_id'].nunique()} series, {len(df):,} rows")
    if "lag_14" not in df.columns:
        raise SystemExit("the table has no lag_14 column; headline rows cannot be chosen")
    feat = config.feature_columns(df)
    train, val = config.rows(df, "train"), config.rows(df, "val")
    y_tr, y_va = train["y"].to_numpy(float), val["y"].to_numpy(float)
    head = val["lag_14"].notna().to_numpy()
    print(f"train rows {len(train):,} | val valid rows {len(val):,} | headline rows (lag_14 present) "
          f"{int(head.sum()):,} | {len(feat)} features")
    exp = EXPECTED.get(args.dataset)
    if exp and not args.quick and not args.data_file:
        for k, got in [("train", len(train)), ("val", len(val)), ("headline", int(head.sum()))]:
            if got != exp[k]:
                print(f"WARNING: {k} rows {got:,}, expected {exp[k]:,}")

    n_fits = sum(len(grid_points(REGISTRY[m]["grid"])) for m in order)
    done, spent = 0, 0.0
    # Table order follows the registry (rf, ctrl_rf, pca_rf, dt)
    tags = [run_name(m, args.encoding or REGISTRY[m]["encoding"]) for m in sorted(order, key=list(REGISTRY).index)]
    best, run_rows = {}, []                           # best[model] = dict; run_rows = every fit of this run

    for name in order:
        spec = REGISTRY[name]
        enc = args.encoding or spec["encoding"]
        tag = run_name(name, enc)                     # name used in every output
        base = inherited_params(spec["depends_on"], enc, best, log_path) if spec["depends_on"] else {}
        cache = None                                  # non-PCA models encode the table once
        cands = []                                    # fits that could still be picked (see pick_best)
        for point in grid_points(spec["grid"]):
            params = {**base, **point}
            K = params.get("K") if spec["pca"] else None
            est_params = {k: v for k, v in params.items() if k != "K"}
            if cache is None or spec["pca"]:
                cache = prepare(spec, enc, feat, train, val, K)
            Xtr, Xva, pca, pca_s = cache
            est, yhat, fit_s, pred_s = fit_pred(spec, est_params, Xtr, y_tr, Xva, args.n_jobs)
            m = evaluate(y_va, yhat, head)
            row = {"run_id": run_id, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "dataset": args.dataset,
                   "model": tag, "encoding": enc, "K": K, "params": json.dumps(params, sort_keys=True), **m,
                   "fit_s": round(fit_s + pca_s, 2), "predict_s": round(pred_s, 2),
                   "n_train_rows": len(train), "n_features": Xtr.shape[1], "rows_headline": int(head.sum()),
                   "rows_val": len(val), "quick": args.quick,
                   "n_leaves": est.get_n_leaves() if hasattr(est, "get_n_leaves") else None,
                   "tree_depth": est.get_depth() if hasattr(est, "get_depth") else None}
            append_log(log_path, row)                 # written now, so a crash loses nothing
            run_rows.append(row)
            done += 1
            spent += fit_s + pca_s + pred_s
            eta = f", about {spent / done * (n_fits - done) / 60:.1f} min left" if done < n_fits else ""
            print(f"[{done}/{n_fits}] {tag} {json.dumps(params, sort_keys=True)}: WAPE {m['WAPE']:.4f} "
                  f"NSC3:1 {m['NSC_3to1']:.4f} | fit {row['fit_s']:.0f}s predict {pred_s:.0f}s{eta}")
            cands.append({"WAPE": m["WAPE"], "row": row, "params": params, "est": est, "pca": pca,
                          "yhat": yhat, "cols": list(Xtr.columns), "enc": enc, "K": K})
            # Keep only fits that can still be picked (the lowest WAPE only goes down), to save memory
            limit = min(c["WAPE"] for c in cands) * (1 + (spec.get("pick_tol") or 0))
            cands = [c for c in cands if c["WAPE"] <= limit]
            del est, yhat

        b, lowest = pick_best(cands, spec)
        if b is not lowest:
            print(f"pick {tag} (within {spec['pick_tol']:.0%} of the best, simplest): {describe(b)}\n"
                  f"     lowest WAPE was                      {describe(lowest)}")
        best[tag] = b
        cands = None

        # Save the best fit of this model
        pred = val[["series_id", "date", "y"]].assign(
            yhat=b["yhat"], q=b["yhat"], model=tag, split="val", valid=val["valid"].to_numpy(), in_baseline=head)
        pred.to_parquet(PREDS_DIR / f"{prefix}_{tag}_val{sfx}.parquet", index=False)
        mp = MODELS_DIR / f"{prefix}_{tag}{sfx}.joblib"
        joblib.dump({"model": tag, "estimator": b["est"], "pca": b["pca"], "encoding": b["enc"],
                     "features": feat, "columns": b["cols"], "params": b["params"], "K": b["K"],
                     "dataset": args.dataset, "random_state": config.RANDOM_STATE}, mp, compress=3)
        pd.DataFrame({"feature": b["cols"], "importance": b["est"].feature_importances_}
                     ).sort_values("importance", ascending=False
                                   ).to_csv(config.OUT_DIR / f"{prefix}_{tag}_importance{sfx}.csv", index=False)
        update_results(res_path, {**b["row"], "device": "cpu", "model_size_mb": round(mp.stat().st_size / 1e6, 1)})
        print(f"saved {tag}: preds, {mp.name} ({mp.stat().st_size / 1e6:.0f} MB), importance, results row")
        b["est"] = None                                # free memory before the next model

    # Summary table
    cols = ["model", "K", "WAPE", "MAE", "RMSE", "NSC_1to1", "NSC_3to1", "NSC_9to1", "WAPE_all"]
    parts = []
    scores = config.ROOT / "report" / f"{prefix}_scores.csv"
    if scores.exists() and not args.quick:
        bl = pd.read_csv(scores)
        bl = bl[bl["split"] == "val"].rename(columns={"NSC": "NSC_3to1"})
        parts.append(bl.assign(K=np.nan, model="baseline " + bl["model"]))
    for tag in tags:
        if best[tag]["K"] is not None:                 # K=9 (no reduction) next to plain rf, same other params
            k9 = [r for r in run_rows if r["model"] == tag and r["K"] == len(PCA_COLS)]
            if k9 and k9[0] is not best[tag]["row"]:
                parts.append(pd.DataFrame(k9).assign(model=tag + " (K=%d)" % len(PCA_COLS)))
        parts.append(pd.DataFrame([best[tag]["row"]]))
    # Drop empty frames and all-NA columns first: concat of those raises a FutureWarning
    parts = [d.dropna(axis=1, how="all") for d in parts]
    table = pd.concat([d for d in parts if len(d)], ignore_index=True).reindex(columns=cols)
    print("\nVal, headline rows (q = yhat). Baseline NSC is 3:1.")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}", na_rep="-"))
    if args.quick:
        print("\nQUICK RUN: these numbers are not reportable.")


if __name__ == "__main__":
    main()
