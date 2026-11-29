"""The single test-set run for the Favorita benchmark. Nothing is tuned or chosen here.

Run from the repo root:
  python -m pipeline.benchmark_m5.final_test --dataset favorita_v1 --dry-run        # rehearsal, never reads test
  python -m pipeline.benchmark_m5.final_test --dataset favorita_v1 --confirm-test   # the real, one-time run
        [--n-jobs -1]

Frozen settings, all read from the logs/results of the val runs (nothing typed by hand):
  models      the winner of every model in <prefix>_results.csv (incl. ctrl_* and pca_*), checked against
              the cell in <prefix>_tuning_log.csv
  k           best k per (model, ratio) from <prefix>_stock_kscan.csv (incl. baselines naive14, wkmean4;
              their logged val WAPE is the k-scan's NSC 1:1 at k=1, which equals WAPE)
  quantile    depth and tree count per alpha from <prefix>_stock_quantile_log.csv (lowest val NSC; ties:
              smaller depth), cross-checked with <prefix>_stock_quantile.csv

Steps
  1. Load each winner from MODELS_DIR (files pickled before the reorg load through compat_load.py, which maps the old
     top-level module names to their new paths and refuses ambiguous ones); a missing file is refitted on TRAIN rows only with its logged
     settings (seed 42; hgb/xgb with the logged tree count, so val is not used to pick it). The three
     quantile XGBoost models (alpha 0.5, 0.75, 0.9) are always refitted on train only at their logged
     depth and tree count. val and test rows are never fitted on.
  2. GATE on val (test is not read before it passes): headline WAPE of every model and baseline, val NSC
     of the quantile models, val NSC at the logged best k (shows the k really belongs to that model) and
     the row counts, each against the logged number. Any |diff| > 1e-4 prints the table and aborts.
  3. Predict on test rows(df, "test", allow_test=True). Headline rows = valid rows with lag_14 (same
     definition as val). WAPE_all = WAPE on all valid rows (not defined for the baselines).
  4. Score at all 6 ratios (1:1 2:1 3:1 5:1 9:1 19:1): method A (q = yhat), B (q = k * yhat, the val k) for every model and baseline,
     C (quantile model with alpha = tau; 1:1, 3:1, 9:1 only) for the quantile rows. "policy" = xgb with B at 1:1 and 3:1,
     xgbq90 with C at 9:1.

Output: written to a temp folder, then renamed into place when everything succeeded.
  final_models/<dataset>/   the app contract (check it with: python -m pipeline.benchmark_m5.check_app_files <folder>)
    xgb.joblib                the live model: the bundle (estimator, encoding, features, columns, params, best_iter,
                              + cat_levels); predict with iteration_range=(0, best_iter), clip at 0
    features_test.parquet     series_id, date + the model features of every evaluated row
    series_meta.csv           series_id + the dataset's labels (config.py meta_cols; Favorita: store_nbr, family, city, type,
                              cluster; M5: store_id, state_id, item_id, dept_id, cat_id)
    model_test_yhat.parquet   series_id, date + yhat of every model and baseline (float32; baselines only on headline rows)
    policy_test_preds.parquet keys, y, yhat (xgb) and the policy's q per ratio
    test_scores.csv           A and B at all 6 ratios, C at 1:1 / 3:1 / 9:1, + policy rows
    k_table.csv               val k per model and ratio (tau, k, edge)
    k_curves.csv, results.csv, split_summary.json, importance/<model>.csv   copies of the val-run result files
    manifest.json             git hash, versions, seed, every setting used, gate table, live check
    .test_done                the lock, written last (real run only)
    xgbq50|75|90.joblib       the quantile models (written, but the app does not use them and git ignores them)
  PREDS_DIR/<prefix>_<model>_test.parquet   the full per-model test predictions (baselines in the format
                            of data_prep/baselines.py)
Live check, before anything is published (and so before the lock): reload xgb.joblib alone, predict 100 random
rows (seed 42) of features_test.parquet exactly as predict() does, assert |diff| < 1e-6 against the saved yhat.
Every XGBoost model (xgb, ctrl_xgb, pca_xgb, xgbq*) is switched to device="cpu" right after it is loaded or refitted,
before the gate, so every saved yhat, the live check and the app predict on the CPU; xgb.joblib is dumped with
device="cpu". (The quantile models are still trained on the GPU if there is one.) The folder size is
printed, with a warning when a tracked file is over 50 MB or the tracked total is over 100 MB.
Protections: --confirm-test is required for the real run; it refuses to run when .test_done exists.
--dry-run does the same on ALL headline VAL rows standing in for test (complete series, real file sizes),
writes only to final_models/<dataset>/_dryrun/ (the full per-model predictions in _dryrun/preds_full/), never
reads test and never writes the lock. It does the live check too.
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from pipeline import paths
from pipeline.benchmark_m5 import compat_load, config, train
from pipeline.benchmark_m5.registry import REGISTRY, xgb_used_device
from pipeline.benchmark_m5.stock_kscan import RATIOS, weighted_coverage
from pipeline.benchmark_m5.stock_quantile import ALPHAS, make_quantile
from pipeline.data_prep import baselines as B, features as F, metrics     # Team A

SHOW_RATIOS = ["1:1", "3:1", "9:1"]          # the summary table printed at the end (the files hold all six)

TOL = 1e-4                                   # gate: largest allowed |recomputed - logged|
BASELINES = ["naive14", "wkmean4"]
QUANT = {a: f"xgbq{round(a * 100)}" for a in ALPHAS}                       # {0.5: "xgbq50", ...}
POLICY = {"1:1": ("xgb", "B"), "3:1": ("xgb", "B"), "9:1": ("xgbq90", "C")}
LIVE_CHECK_ROWS = 100
LIVE_CHECK_TOL = 1e-6
SINGLE_FILE_WARN_MB = 50                      # warn: any single tracked file above this
TOTAL_WARN_MB = 100                           # warn: tracked total above this
SCORE_COLS = ["model", "method", "ratio", "k", "WAPE", "WAPE_all", "NSC", "MAE", "RMSE",
              "coverage", "coverage_w", "n_rows", "source_model"]


# ---------- 1. frozen settings (logs and results only) ----------
def load_frozen(prefix, dataset):
    res_dir = paths.results(prefix)

    def need(name):
        p = res_dir / name
        if not p.exists():
            raise SystemExit(f"missing {p}: the frozen settings are read from the val-run logs")
        return pd.read_csv(p)

    # models: the winner row of every model, and its cell must exist in the tuning log
    res = need(f"{prefix}_results.csv")
    res = res[(res["dataset"] == dataset) & (res["quick"].astype(str) == "False")]
    if res["model"].duplicated().any():
        raise SystemExit(f"{prefix}_results.csv has several rows for: {sorted(res['model'][res['model'].duplicated()])}")
    log = need(f"{prefix}_tuning_log.csv")
    log = log[(log["dataset"] == dataset) & (log["quick"].astype(str) == "False")]
    winners = {}
    for _, r in res.iterrows():
        tag = r["model"]
        if tag not in REGISTRY:
            raise SystemExit(f"model '{tag}' in the results is not in registry.py (an encoding ablation?); not supported here")
        params = json.loads(r["params"])
        cells = log[(log["model"] == tag) & (log["encoding"] == r["encoding"])]
        if train.canon(params) not in {train.canon(json.loads(p)) for p in cells["params"]}:
            raise SystemExit(f"winner of '{tag}' ({r['params']}) has no cell in the tuning log")
        winners[tag] = {"model": tag, "encoding": r["encoding"], "params": params,
                        "K": int(params["K"]) if "K" in params else None,
                        "best_iter": None if pd.isna(r["best_iter"]) else int(r["best_iter"]),
                        "logged_WAPE": float(r["WAPE"]), "n_train_rows": int(r["n_train_rows"]),
                        "rows_val": int(r["rows_val"]), "rows_headline": int(r["rows_headline"])}
    if not winners:
        raise SystemExit(f"no non-quick results for {dataset} in {prefix}_results.csv")
    if "xgb" not in winners:
        raise SystemExit("the policy needs the xgb winner, which is not in the results")

    # k per (model, ratio), baselines included (kscan names them "baseline <name>")
    ks = need(f"{prefix}_stock_kscan.csv")
    kscan = {}
    for _, r in ks.iterrows():
        kscan[(r["model"].replace("baseline ", ""), r["ratio"])] = {
            "k": float(r["best_k"]), "tau": float(r["tau"]), "edge": bool(r["edge"]),
            "nsc_at_k1": float(r["nsc_at_k1"]), "nsc_at_best_k": float(r["nsc_at_best_k"])}
    for m in list(winners) + BASELINES:
        for ratio in RATIOS:
            if (m, ratio) not in kscan:
                raise SystemExit(f"{prefix}_stock_kscan.csv has no row for ({m}, {ratio}); rerun stock_kscan.py")

    # the k-scan curves (copied to the app) must agree with the k table
    cur = need(f"{prefix}_stock_kscan_curves.csv")
    cur["model"] = cur["model"].str.replace("baseline ", "", regex=False)
    chk = cur.merge(ks.assign(model=ks["model"].str.replace("baseline ", "", regex=False))[["model", "ratio", "best_k", "nsc_at_best_k"]],
                    on=["model", "ratio"])
    chk = chk[np.isclose(chk["k"], chk["best_k"])]
    if len(chk) != len(ks) or (chk["nsc"] - chk["nsc_at_best_k"]).abs().max() > 1e-9:
        raise SystemExit(f"{prefix}_stock_kscan_curves.csv does not match {prefix}_stock_kscan.csv; rerun stock_kscan.py")

    # quantile models: lowest val NSC over the logged depths (latest row of each depth), ties: smaller depth
    ql = need(f"{prefix}_stock_quantile_log.csv")
    ql = ql[(ql["dataset"] == dataset) & (ql["quick"].astype(str) == "False")]
    ql = ql.sort_values("run_id", kind="stable").drop_duplicates(["alpha", "max_depth"], keep="last")
    summ = need(f"{prefix}_stock_quantile.csv").set_index("alpha")
    quant = {}
    for alpha, ratio in ALPHAS.items():
        g = ql[np.isclose(ql["alpha"], alpha)]
        if g.empty:
            raise SystemExit(f"{prefix}_stock_quantile_log.csv has no rows for alpha {alpha}")
        best = min(g.itertuples(), key=lambda r: (r.nsc, r.max_depth))
        s = summ.loc[alpha]
        if int(s["best_depth"]) != int(best.max_depth) or int(s["trees"]) != int(best.trees):
            raise SystemExit(f"alpha {alpha}: the log's best (depth {best.max_depth}, trees {best.trees}) differs from "
                             f"{prefix}_stock_quantile.csv (depth {s['best_depth']}, trees {s['trees']}); resolve before the test run")
        quant[alpha] = {"alpha": alpha, "ratio": ratio, "name": QUANT[alpha], "depth": int(best.max_depth),
                        "trees": int(best.trees), "logged_nsc": float(best.nsc)}

    # baselines: logged val WAPE at full precision. NSC at 1:1 with q = yhat (k = 1) is exactly WAPE
    # (|y - q| summed over sum y); the k-scan stores it, while scores.csv rounds to 4 decimals.
    base_logged = {m: kscan[(m, "1:1")]["nsc_at_k1"] for m in BASELINES}
    summary = json.loads((res_dir / f"{prefix}_split_summary.json").read_text()) if (res_dir / f"{prefix}_split_summary.json").exists() else None
    if summary is None:
        raise SystemExit(f"missing {prefix}_split_summary.json (a contract file, and the expected row counts)")
    return {"winners": winners, "kscan": kscan, "quant": quant, "baseline_wape": base_logged,
            "split_summary": summary, "curves_path": res_dir / f"{prefix}_stock_kscan_curves.csv"}


# ---------- 2. models ----------
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_cpu(est):
    """XGBoost models predict on the CPU, as the app does, so saved yhat, live check and app all agree.
    Sets device on the scikit-learn object and on its booster, and checks both took."""
    if hasattr(est, "get_booster"):
        est.set_params(device="cpu")
        est.get_booster().set_param({"device": "cpu"})
        if est.get_params().get("device") != "cpu" or xgb_used_device(est) != "cpu":
            raise SystemExit(f"could not switch an XGBoost model to device=cpu (params: {est.get_params().get('device')}, "
                             f"booster: {xgb_used_device(est)})")
    return est


def get_bundle(w, prefix, ctx):
    """The winner: its saved file if there is one, else a refit on train rows only."""
    tag, spec = w["model"], REGISTRY[w["model"]]
    path = config.MODELS_DIR / f"{prefix}_{tag}.joblib"
    if path.exists():
        seen = set()
        b = compat_load.load(path, seen)               # files pickled before the reorg name old top-level modules
        if seen:
            print(f"{tag}: {path.name} was pickled before the reorg; old module names mapped: "
                  + ", ".join(f"{m} -> {compat_load.OLD_TO_NEW[m]}" for m in sorted(seen)))
        if train.canon(b["params"]) != train.canon(w["params"]) or b.get("K") != w["K"]:
            raise SystemExit(f"{path.name} holds {b['params']} (K={b.get('K')}), the logged winner is {w['params']}; "
                             "delete the file to refit it, or fix the log")
        to_cpu(b["estimator"])
        return {**b, "source": "loaded", "file": str(path), "sha256": sha256(path), "old_names_mapped": sorted(seen)}
    if spec.get("fit") and w["best_iter"] is None:
        raise SystemExit(f"{tag}: no saved model and no logged best_iter; refitting would have to search on val")
    print(f"{tag}: {path.name} not found, refitting on train rows only")
    ns = argparse.Namespace(n_jobs=ctx["n_jobs"], dataset=ctx["dataset"], quick=False)
    fitargs = (ctx["feat"], ctx["train"], ctx["val"], ctx["y_tr"], ctx["y_va"], ctx["head"], ns, "final_test")
    c = train.fit_cell(spec, w["encoding"], tag, w["params"], {"cache": None}, *fitargs,
                       best_iter=w["best_iter"] if spec.get("fit") else None)
    return {"model": tag, "estimator": to_cpu(c["est"]), "pca": c["pca"], "encoding": w["encoding"], "features": ctx["feat"],
            "columns": c["cols"], "params": w["params"], "K": w["K"], "best_iter": w["best_iter"],
            "source": "refit", "file": None, "sha256": None, "old_names_mapped": []}


def predict(b, rows):
    """yhat for the given rows, the way train.py made it (same encoding, PCA step, clip at 0)."""
    X = rows[b["features"]]
    if b["pca"] is not None:
        X = b["pca"].transform(X)
    cols = list(X.columns) if b["pca"] is not None else list(b["features"])
    Xe = F.model_input(X, features=cols, encoding=b["encoding"])
    if list(Xe.columns) != list(b["columns"]):
        raise SystemExit(f"{b['model']}: the encoded columns differ from the ones the model was fitted on")
    est, kw = b["estimator"], {}
    if hasattr(est, "get_booster"):
        if b.get("best_iter"):
            kw["iteration_range"] = (0, int(b["best_iter"]))        # the trees kept on val (as registry.fit_xgb)
    return np.clip(est.predict(Xe, **kw), 0, None)


def fit_quantile_models(quant, Xtr, ytr, n_jobs):
    """Train-only fit at the logged depth and tree count (no early stopping, so no val rows are used)."""
    out = {}
    for alpha, q in quant.items():
        est = make_quantile(alpha, q["depth"], n_jobs, trees=q["trees"])
        t = time.time()
        est.fit(Xtr, ytr, verbose=False)
        print(f"refit {q['name']} (alpha {alpha}, depth {q['depth']}, {q['trees']} trees) in {time.time() - t:.0f}s")
        out[alpha] = to_cpu(est)                      # trained on the GPU if there is one, predicts on the CPU
    return out


def predict_quantile(est, feat, rows):
    return np.clip(est.predict(F.model_input(rows, features=feat, encoding="category")), 0, None)


# ---------- baselines ----------
def load_baselines(prefix, split):
    """naive14 and wkmean4 for one split from Team A's baselines.py on valid rows with both present.
    split == "val" never reads test rows (val lags only reach back into train)."""
    path = paths.interim(prefix) / f"{prefix}_split.parquet"
    splits = ["train", "val"] if split == "val" else ["train", "val", "test"]
    df = pd.read_parquet(path, columns=["series_id", "date", "y", "split", "valid"],
                         filters=[("split", "in", splits)])
    df = B.baselines(B.add_lags(df))
    df = df[(df["split"] == split) & df["valid"]]
    return df[["series_id", "date", "y"] + BASELINES]


def _keys(df):
    return pd.DataFrame({"series_id": df["series_id"].astype(str).to_numpy(),
                         "date": pd.to_datetime(df["date"]).astype("datetime64[ns]").to_numpy()})


def align_baselines(rows, head, bl):
    """Baseline predictions as arrays over `rows` (NaN outside the headline rows), same row order."""
    m = _keys(rows[head]).merge(_keys(bl).assign(y=bl["y"].to_numpy(float), naive14=bl["naive14"].to_numpy(float),
                                                 wkmean4=bl["wkmean4"].to_numpy(float)),
                                on=["series_id", "date"], how="left", validate="one_to_one")
    if m["naive14"].isna().any():
        raise SystemExit(f"{int(m['naive14'].isna().sum())} headline rows have no baseline prediction; "
                         "the baselines and the model rows are not the same rows")
    if not np.allclose(m["y"].to_numpy(), rows.loc[head, "y"].to_numpy(float)):
        raise SystemExit("baseline rows and feature rows disagree on y")
    out = {}
    for name in BASELINES:
        a = np.full(len(rows), np.nan)
        a[head] = m[name].to_numpy()
        out[name] = a
    return out


# ---------- 3. gate ----------
def gate(frozen, bundles, qmodels, ctx, val, y_va, head, bl_val):
    """Recompute val numbers and compare with the logged ones. Returns (table, passed)."""
    rows = []

    def add(item, logged, got, tol=TOL):
        rows.append({"item": item, "logged": logged, "recomputed": got, "diff": got - logged,
                     "ok": bool(abs(got - logged) <= tol)})

    w0 = frozen["winners"]
    for field, got in [("n_train_rows", len(ctx["train"])), ("rows_val", len(val)), ("rows_headline", int(head.sum()))]:
        for tag in sorted(w0):
            if w0[tag][field] != got:
                add(f"{tag} {field}", w0[tag][field], got, tol=0)
    yh = y_va[head]
    for tag, b in bundles.items():
        yhat = predict(b, val)
        add(f"{tag} val WAPE", frozen["winners"][tag]["logged_WAPE"], metrics.wape(yh, yhat[head]))
        for ratio, (cu, co) in RATIOS.items():
            ks = frozen["kscan"][(tag, ratio)]
            add(f"{tag} val NSC {ratio} at k={ks['k']:.2f}", ks["nsc_at_best_k"],
                metrics.nsc(yh, ks["k"] * yhat[head], cu, co))
        del yhat
    for name in BASELINES:
        y, yhat = bl_val["y"].to_numpy(float), bl_val[name].to_numpy(float)
        add(f"{name} val WAPE", frozen["baseline_wape"][name], metrics.wape(y, yhat))
        for ratio, (cu, co) in RATIOS.items():
            ks = frozen["kscan"][(name, ratio)]
            add(f"{name} val NSC {ratio} at k={ks['k']:.2f}", ks["nsc_at_best_k"], metrics.nsc(y, ks["k"] * yhat, cu, co))
    if len(bl_val) != int(head.sum()):
        add("baseline val rows", int(head.sum()), len(bl_val), tol=0)
    for alpha, q in frozen["quant"].items():
        cu, co = RATIOS[q["ratio"]]
        add(f"{q['name']} val NSC {q['ratio']}", q["logged_nsc"],
            metrics.nsc(yh, predict_quantile(qmodels[alpha], ctx["feat"], val)[head], cu, co))
    table = pd.DataFrame(rows)
    return table, bool(table["ok"].all())


# ---------- 4. scoring ----------
def score_row(model, source, method, ratio, k, y, yhat, q, head):
    cu, co = RATIOS[ratio]
    yh, yhh, qh = y[head], yhat[head], q[head]
    all_ok = not np.isnan(yhat).any()
    return {"model": model, "method": method, "ratio": ratio, "k": k,
            "WAPE": metrics.wape(yh, yhh), "WAPE_all": metrics.wape(y, yhat) if all_ok else np.nan,
            "NSC": metrics.nsc(yh, qh, cu, co), "MAE": metrics.mae(yh, yhh), "RMSE": metrics.rmse(yh, yhh),
            "coverage": float(np.mean(yh <= qh)), "coverage_w": weighted_coverage(yh, yhh, qh),
            "n_rows": int(head.sum()), "source_model": source}


def score_all(frozen, ev_y, head, preds, qpreds, bpreds):
    rows = []
    for tag in list(preds) + BASELINES:
        yhat = preds[tag] if tag in preds else bpreds[tag]
        for ratio in RATIOS:
            k = frozen["kscan"][(tag, ratio)]["k"]
            rows.append(score_row(tag, tag, "A", ratio, 1.0, ev_y, yhat, yhat, head))
            rows.append(score_row(tag, tag, "B", ratio, k, ev_y, yhat, k * yhat, head))
    for alpha, q in frozen["quant"].items():
        rows.append(score_row(q["name"], q["name"], "C", q["ratio"], np.nan, ev_y, qpreds[alpha], qpreds[alpha], head))
    table = pd.DataFrame(rows)
    pol = []
    for ratio, (src, method) in POLICY.items():
        r = table[(table["model"] == src) & (table["method"] == method) & (table["ratio"] == ratio)]
        assert len(r) == 1, (src, method, ratio)
        pol.append(r.assign(model="policy"))
    return pd.concat([table] + pol, ignore_index=True)[SCORE_COLS]


def policy_frame(frozen, ev, head, preds, qpreds):
    """Keys, y, yhat (xgb) and the policy's q per ratio, for every valid evaluation row."""
    out = ev[["series_id", "date", "y"]].reset_index(drop=True)
    out["yhat"] = preds["xgb"]
    for ratio, (src, method) in POLICY.items():
        col = "q_" + ratio.replace(":", "to")
        if method == "B":
            out[col] = frozen["kscan"][(src, ratio)]["k"] * preds[src]
        else:
            out[col] = qpreds[[a for a, q in frozen["quant"].items() if q["name"] == src][0]]
    out["in_baseline"] = head
    return out


def pred_frame(tag, ev, yhat, head, split):
    return ev[["series_id", "date", "y"]].reset_index(drop=True).assign(
        yhat=yhat, q=yhat, model=tag, split=split, valid=ev["valid"].to_numpy(), in_baseline=head)


# ---------- categorical levels ----------
def cat_levels(rows, feat):
    """{column: levels in order} of every categorical feature, as the models saw them in training."""
    return {c: list(rows[c].cat.categories) for c in feat if str(rows[c].dtype) == "category"}


def align_cats(rows, levels):
    """Same labels, but with exactly the training levels in the training order. Models read category CODES,
    so a frame read separately (test) must not carry its own level order. Returns (rows, {col: n unseen})."""
    rows, unseen = rows.copy(), {}
    for c, lv in levels.items():
        n0 = int(rows[c].isna().sum())
        rows[c] = rows[c].cat.set_categories(lv)
        if int(rows[c].isna().sum()) > n0:
            unseen[c] = int(rows[c].isna().sum()) - n0       # a label never seen in training -> missing
    return rows, unseen


# ---------- 5. outputs ----------
def f32(df):
    """float64 -> float32 (the models only ever see float32)."""
    return df.astype({c: "float32" for c in df.columns if df[c].dtype == "float64"})


def yhat_wide(ev, preds, bpreds):
    """series_id, date + one float32 yhat column per model and baseline (baselines: NaN outside the headline rows)."""
    out = pd.DataFrame({"series_id": ev["series_id"], "date": ev["date"]})
    for tag, yhat in {**preds, **bpreds}.items():
        out[tag] = np.asarray(yhat, np.float32)
    return out


def live_check(folder, seed=config.RANDOM_STATE, n=LIVE_CHECK_ROWS, tol=LIVE_CHECK_TOL):
    """What the app does, from the written files only: reload xgb.joblib, predict n random rows of
    features_test.parquet with predict() (iteration_range=(0, best_iter), clip at 0), compare with the saved yhat."""
    folder = Path(folder)
    b = joblib.load(folder / "xgb.joblib")
    est = b["estimator"]
    if hasattr(est, "get_booster") and (est.get_params().get("device") != "cpu" or xgb_used_device(est) != "cpu"):
        raise SystemExit(f"live check: xgb.joblib was saved with device {est.get_params().get('device')!r} "
                         f"(booster {xgb_used_device(est)!r}); the app must get a CPU model")
    X = pd.read_parquet(folder / "features_test.parquet")
    saved = pd.read_parquet(folder / "policy_test_preds.parquet", columns=["series_id", "date", "yhat"])
    if len(X) != len(saved) or not (X["series_id"].astype(str).to_numpy() == saved["series_id"].astype(str).to_numpy()).all() \
            or not (X["date"].to_numpy() == saved["date"].to_numpy()).all():
        raise SystemExit("live check: features_test.parquet and policy_test_preds.parquet are not the same rows")
    for c, lv in b.get("cat_levels", {}).items():
        if list(X[c].cat.categories) != list(lv):
            raise SystemExit(f"live check: the levels of '{c}' in features_test.parquet differ from the bundle's cat_levels "
                             "(the category codes would not match what the model was trained on)")
    idx = np.sort(np.random.default_rng(seed).choice(len(X), size=min(n, len(X)), replace=False))
    yhat = predict(b, X.iloc[idx])
    diff = float(np.abs(yhat - saved["yhat"].to_numpy()[idx]).max())
    if not diff < tol:
        raise SystemExit(f"LIVE CHECK FAILED: max |diff| {diff:.3g} >= {tol:g} between xgb.joblib predictions and the saved "
                         f"yhat ({len(idx)} rows, seed {seed}); nothing was published and no lock was written")
    return {"rows": len(idx), "seed": seed, "max_abs_diff": diff, "tolerance": tol}


def folder_size(path):
    return {str(p.relative_to(path)): p.stat().st_size for p in sorted(Path(path).rglob("*")) if p.is_file()}


def git_ignored(rel):
    """Is this file (path relative to the final_models folder) kept out of git by .gitignore?"""
    rel = str(rel).replace("\\", "/")
    return rel.startswith(("preds_full/", "_dryrun/")) or (rel.rsplit("/", 1)[-1].startswith("xgbq") and rel.endswith(".joblib"))


def size_warnings(files):
    """(tracked total in bytes, [warnings]) for {relative path: bytes}. Only files git tracks count."""
    tracked = {k: v for k, v in files.items() if not git_ignored(k)}
    total, warns = sum(tracked.values()), []
    for k, v in sorted(tracked.items(), key=lambda kv: -kv[1]):
        if v / 1e6 > SINGLE_FILE_WARN_MB:
            warns.append(f"{k} is {v / 1e6:.0f} MB, over {SINGLE_FILE_WARN_MB} MB per file "
                         "(GitHub warns at 50 MB and rejects files over 100 MB)")
    if total / 1e6 > TOTAL_WARN_MB:
        warns.append(f"{total / 1e6:.0f} MB tracked in git, over the {TOTAL_WARN_MB} MB total")
    return total, warns


def report_size(files, label):
    total, warns = size_warnings(files)
    tracked = {k: v for k, v in files.items() if not git_ignored(k)}
    big = sorted(tracked.items(), key=lambda kv: -kv[1])[:4]
    print(f"\nsize of {label}: {total / 1e6:.1f} MB tracked in git ({len(tracked)} files; all files {sum(files.values()) / 1e6:.1f} MB); "
          "largest: " + ", ".join(f"{k} {v / 1e6:.1f} MB" for k, v in big))
    for w in warns:
        print("WARNING:", w)
    return total


def git_info():
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=paths.ROOT, capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception:
            return None
    return {"commit": run("rev-parse", "HEAD") or None, "dirty": bool(run("status", "--porcelain"))}


def versions():
    from importlib.metadata import version
    v = {"python": platform.python_version(), "platform": platform.platform()}
    for p in ["pandas", "numpy", "pyarrow", "scikit-learn", "xgboost", "joblib"]:
        try:
            v[p] = version(p)
        except Exception as e:
            v[p] = f"not installed ({e})"
    return v


def publish(tmp, target):
    """Move the finished temp folder into place: one rename if target is absent or empty, else file by file."""
    if not target.exists() or not any(target.iterdir()):
        if target.exists():
            target.rmdir()
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp, target)
        return
    for p in sorted(tmp.rglob("*")):
        if p.is_file():
            dest = target / p.relative_to(tmp)
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(p, dest)
    shutil.rmtree(tmp)


def move_files(files, dest_dir):
    dest_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        os.replace(f, dest_dir / f.name)


# ---------- main ----------
def main(argv=None):
    ap = argparse.ArgumentParser(description="The single test-set run (see the module docstring).")
    ap.add_argument("--dataset", default="favorita_v1")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true",
                      help="same pipeline on a 5%% subsample of val rows; never reads test, never writes the lock")
    mode.add_argument("--confirm-test", action="store_true", help="the real, one-time test run")
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args(argv)
    dry = args.dry_run
    cfg = config.use(args.dataset)                # models, preds and results of this dataset
    prefix = cfg["prefix"]
    out_root = paths.FINAL_MODELS / args.dataset.split("_")[0]
    lock = out_root / ".test_done"
    if not dry and lock.exists():
        raise SystemExit(f"REFUSED: {lock} exists, the test set was already used ({lock.read_text().strip()[:200]})")
    t0 = time.time()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    tmp = paths.FINAL_MODELS / f".tmp_final_test_{stamp}_{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    try:
        _run(args, cfg, prefix, out_root, lock, tmp, t0, dry)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)      # gone after a successful publish; an aborted run leaves nothing behind


def _run(args, cfg, prefix, out_root, lock, tmp, t0, dry):
    frozen = load_frozen(prefix, args.dataset)
    print(f"frozen settings: {len(frozen['winners'])} models ({', '.join(frozen['winners'])}); "
          f"quantile {[(q['name'], q['depth'], q['trees']) for q in frozen['quant'].values()]}")

    # train + val rows only; test rows are not read before the gate passes
    df = train.load_table(args.dataset, None)
    train.PCA_COLS = cfg["pca_cols"]                  # train.fit_cell reads this global (PCA models)
    feat = config.feature_columns(df)
    tr, va = config.rows(df, "train"), config.rows(df, "val")
    del df
    levels = cat_levels(tr, feat)                     # the category levels, in the order the models were trained with
    va, _ = align_cats(va, levels)
    y_tr, y_va = tr["y"].to_numpy(float), va["y"].to_numpy(float)
    head_va = va["lag_14"].notna().to_numpy()
    ctx = {"n_jobs": args.n_jobs, "dataset": args.dataset, "feat": feat, "train": tr, "val": va,
           "y_tr": y_tr, "y_va": y_va, "head": head_va}

    bundles = {tag: get_bundle(w, prefix, ctx) for tag, w in frozen["winners"].items()}
    qest = fit_quantile_models(frozen["quant"], F.model_input(tr, features=feat, encoding="category"), y_tr, args.n_jobs)

    # ---- gate ----
    table, ok = gate(frozen, bundles, qest, ctx, va, y_va, head_va, load_baselines(prefix, "val"))
    if not ok:
        print("\nGATE FAILED: recomputed val numbers differ from the logged ones (|diff| > %g):" % TOL)
        print(table[~table["ok"]].to_string(index=False, float_format=lambda v: f"{v:.6f}"))
        print("\nfull gate table:")
        print(table.to_string(index=False, float_format=lambda v: f"{v:.6f}"))
        shutil.rmtree(tmp, ignore_errors=True)
        raise SystemExit("aborted before reading any test row")
    print(f"\ngate passed: {len(table)} checks, largest |diff| {table['diff'].abs().max():.2e} (tolerance {TOL:g})")

    # ---- evaluation rows ----
    if dry:
        ev = va[head_va]
        split_name, bl_split = "val", "val"
        print(f"DRY RUN: val stands in for test: all {len(ev):,} headline val rows (valid with lag_14)")
    else:
        te = config.load(args.dataset, filters=[("split", "==", "test")])
        assert set(te["split"].astype(str).unique()) == {"test"}
        ev = config.rows(te, "test", allow_test=True)
        del te
        split_name, bl_split = "test", "test"
        print(f"TEST rows (valid): {len(ev):,}")
    ev, unseen = align_cats(ev.reset_index(drop=True), levels)
    if unseen:
        print(f"WARNING: labels never seen in training became missing: {unseen}")
    if not dry:
        s = frozen["split_summary"]
        if ev["date"].min() < pd.Timestamp(s["test_start"]) or ev["date"].max() > pd.Timestamp(s["test_end"]):
            raise SystemExit(f"test rows span {ev['date'].min().date()}..{ev['date'].max().date()}, "
                             f"the split summary says {s['test_start']}..{s['test_end']}")
        if len(ev) != s["rows_by_split"]["test"]["valid"]:
            raise SystemExit(f"{len(ev):,} valid test rows, the split summary says {s['rows_by_split']['test']['valid']:,}")
    y = ev["y"].to_numpy(float)
    head = ev["lag_14"].notna().to_numpy()
    print(f"headline rows (valid with lag_14): {int(head.sum()):,}")

    preds = {tag: predict(b, ev) for tag, b in bundles.items()}
    qpreds = {a: predict_quantile(e, feat, ev) for a, e in qest.items()}
    bpreds = align_baselines(ev, head, load_baselines(prefix, bl_split))
    scores = score_all(frozen, y, head, preds, qpreds, bpreds)
    policy = policy_frame(frozen, ev, head, preds, qpreds)

    # ---- outputs (temp folder first) ----
    scores.to_csv(tmp / "test_scores.csv", index=False)
    k_table = pd.DataFrame([{"model": m, "ratio": r, "tau": v["tau"], "k": v["k"], "edge": v["edge"],
                             "val_nsc_at_k1": v["nsc_at_k1"], "val_nsc_at_best_k": v["nsc_at_best_k"]}
                            for (m, r), v in frozen["kscan"].items()])
    k_table.to_csv(tmp / "k_table.csv", index=False)
    res_dir = paths.results(prefix)
    shutil.copyfile(frozen["curves_path"], tmp / "k_curves.csv")
    shutil.copyfile(res_dir / f"{prefix}_results.csv", tmp / "results.csv")
    shutil.copyfile(res_dir / f"{prefix}_split_summary.json", tmp / "split_summary.json")
    (tmp / "importance").mkdir()
    no_importance = []
    for tag in bundles:
        src = res_dir / f"{prefix}_{tag}_importance.csv"
        if src.exists():
            shutil.copyfile(src, tmp / "importance" / f"{tag}.csv")
        else:
            no_importance.append(tag)               # e.g. hgb has no feature_importances_
    policy.to_parquet(tmp / "policy_test_preds.parquet", index=False)
    f32(ev[["series_id", "date"] + feat]).to_parquet(tmp / "features_test.parquet", index=False)
    yhat_wide(ev, preds, {n: bpreds[n] for n in BASELINES}).to_parquet(tmp / "model_test_yhat.parquet", index=False)
    sm_cols = cfg["meta_cols"]                        # Favorita: store_nbr, family, city, type, cluster; M5: store, state, item, dept, cat
    pd.concat([tr[sm_cols], va[sm_cols], ev[sm_cols]]).drop_duplicates("series_id").astype(str) \
        .sort_values("series_id").to_csv(tmp / "series_meta.csv", index=False)
    keep = ["model", "estimator", "pca", "encoding", "features", "columns", "params", "K", "best_iter"]
    joblib.dump({**{k: bundles["xgb"][k] for k in keep}, "cat_levels": levels,
                 "random_state": config.RANDOM_STATE, "dataset": args.dataset}, tmp / "xgb.joblib", compress=3)
    for alpha, e in qest.items():
        q = frozen["quant"][alpha]
        joblib.dump({"model": q["name"], "estimator": e, "encoding": "category", "features": feat,
                     "alpha": alpha, "ratio": q["ratio"], "max_depth": q["depth"], "trees": q["trees"],
                     "random_state": config.RANDOM_STATE, "dataset": args.dataset}, tmp / f"{q['name']}.joblib", compress=3)
    for f in sorted(tmp.glob("*.joblib")):             # everything is dumped from the loaded objects: no old module name may survive
        old = compat_load.modules_referenced(f) & compat_load.OLD_NAMES
        if old:
            raise SystemExit(f"{f.name} still refers to old module names {sorted(old)}; nothing was published")
    mode_name = "dry-run (all headline val rows stand in for test)" if dry else "test"
    (tmp / "preds_full").mkdir()
    every = [(tag, preds[tag], None) for tag in bundles] + [(q["name"], qpreds[a], None) for a, q in frozen["quant"].items()] \
        + [(name, bpreds[name], head) for name in BASELINES]
    for tag, yhat, mask in every:
        full = pred_frame(tag, ev, yhat, head, split_name)           # the full version goes to PREDS_DIR
        if mask is not None:                                          # baselines: same columns as data_prep/baselines.py
            full = full[mask].drop(columns="in_baseline")
        full.to_parquet(tmp / "preds_full" / f"{prefix}_{tag}_{split_name}.parquet", index=False)

    # ---- the app's view, from the written files only (before anything is published or locked) ----
    chk = live_check(tmp)
    print(f"live check passed: xgb.joblib alone reproduces the saved yhat of {chk['rows']} random rows of "
          f"features_test.parquet (max |diff| {chk['max_abs_diff']:.2e}, tolerance {chk['tolerance']:g})")

    manifest = {
        "mode": mode_name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()) + " UTC", "dataset": args.dataset,
        "argv": sys.argv[1:], "git": git_info(), "versions": versions(), "random_state": config.RANDOM_STATE,
        "gate": {"tolerance": TOL, "n_checks": len(table), "max_abs_diff": float(table["diff"].abs().max()),
                 "table": table.to_dict("records")},
        "live_check": chk, "xgb_predict_device": "cpu", "unseen_category_rows": unseen, "models_without_importance": no_importance,
        "rows": {"train": len(tr), "val": len(va), "val_headline": int(head_va.sum()),
                 "eval": len(ev), "eval_headline": int(head.sum()), "eval_split": split_name},
        "models": {tag: {"encoding": w["encoding"], "params": w["params"], "K": w["K"], "best_iter": w["best_iter"],
                         "logged_val_WAPE": w["logged_WAPE"], "source": bundles[tag]["source"],
                         "file": bundles[tag]["file"], "file_sha256": bundles[tag]["sha256"],
                         "old_module_names_mapped": bundles[tag]["old_names_mapped"]}
                   for tag, w in frozen["winners"].items()},
        "quantile_models": {q["name"]: {k: v for k, v in q.items() if k != "name"} for q in frozen["quant"].values()},
        "k": {f"{m}|{r}": v["k"] for (m, r), v in frozen["kscan"].items()},
        "policy": {r: {"model": s, "method": m} for r, (s, m) in POLICY.items()},
        "cost_ratios": {r: {"c_u": cu, "c_o": co} for r, (cu, co) in RATIOS.items()},
        "run_time_s": round(time.time() - t0, 1)}
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))

    # ---- publish ----
    shipped = {k: v for k, v in folder_size(tmp).items() if not k.startswith("preds_full")}   # what the folder will hold
    if dry:
        report_size(shipped, "the dry run's final_models folder (about the size of the real run)")
        target = out_root / "_dryrun"
        if target.exists():
            shutil.rmtree(target)                     # only the previous dry run's own output
        publish(tmp, target)
        print(f"dry run written to {target} (full per-model predictions in preds_full/); no lock written")
    else:
        report_size(shipped, str(out_root))
        move_files(sorted((tmp / "preds_full").glob("*.parquet")), config.PREDS_DIR)
        shutil.rmtree(tmp / "preds_full")
        publish(tmp, out_root)
        lock.write_text(json.dumps({"timestamp": manifest["timestamp"], "git": manifest["git"]["commit"]}))
        print(f"test run written to {out_root}; full per-model predictions in {config.PREDS_DIR}; lock {lock.name} written")

    # ---- summary ----
    s = scores[scores["model"] != "policy"].copy()
    wide = s[s["method"].isin(["A", "B"]) & s["ratio"].isin(SHOW_RATIOS)].pivot_table(index="model", columns=["ratio", "method"], values="NSC", sort=False)
    wide.columns = [f"NSC {r} {m}" for r, m in wide.columns]
    first = s[(s["method"] == "A") & (s["ratio"] == "1:1")].set_index("model")[["WAPE", "WAPE_all"]]
    print(f"\nSummary ({split_name}, headline rows, n={int(head.sum()):,}). NSC: A = q=yhat, B = q=k*yhat (val k); the files hold all 6 ratios")
    print(first.join(wide).to_string(float_format=lambda v: f"{v:.4f}", na_rep="-"))
    print("\nQuantile models (method C, alpha = tau):")
    print(scores[scores["method"] == "C"][["model", "ratio", "WAPE", "NSC", "coverage", "coverage_w"]].to_string(
        index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nPolicy:")
    print(scores[scores["model"] == "policy"][["source_model", "method", "ratio", "k", "NSC", "coverage", "coverage_w", "n_rows"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}", na_rep="-"))
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
