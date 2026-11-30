"""Where does the live model (xgb) make its errors on the test window?

Run from the repo root:
  python -m pipeline.analysis.error_overview --dataset favorita
  python -m pipeline.analysis.error_overview --dataset m5

Reads ONLY the files the app reads, from final_models/<dataset>/ (never the raw data, never config.rows("test")):
  policy_test_preds.parquet   series_id, date, y, yhat (xgb), q_1to1, q_3to1, q_9to1, in_baseline
  model_test_yhat.parquet     series_id, date + one yhat column per model (xgb is cross-checked against the policy yhat)
  features_test.parquet       series_id, date + the model features
  series_meta.csv             one row per series
and, if they exist, pipeline/datasets/<dataset>/preds/<prefix>_<model>_val.parquet for the val parts.

Per-dataset differences live in one spec (SPECS, near the top):
  favorita  series_meta: series_id, store_nbr, family, city, type, cluster. features: is_holiday, onpromotion, dow.
            policy k at 3:1 = 1.10. Dimensions: family, store, dow, holiday, promo, volume_tier, month.
            top20_series labels: store_nbr, family. Cross-model group dimension: family (the 10 largest xgb shares).
  m5        series_meta: series_id, store_id, state_id, item_id, dept_id, cat_id. features: dow (0 = Mon .. 6 = Sun), snap (0/1),
            event_Cultural, event_National, event_Religious, event_Sporting (0/1). Policy k at 3:1 = 1.50.
            Dimensions: category (cat_id), dept (dept_id), store (store_id), state (state_id), dow, event ("event" if any of
            the 4 event flags is > 0), snap ("snap day" / "no snap day"), volume_tier, month. No holiday or promo dimension.
            top20_series labels: store_id, item_id. Cross-model group dimension: dept (all 7).
            M5 has no is_holiday column: the script derives is_holiday = any event flag > 0, so that worst_days() (the
            holiday flag of worst10_days.csv) works unchanged; there it means "event day".

Rows: the headline rows (in_baseline: valid rows with lag_14), the rows every score is computed on.
WAPE and NSC come from data_prep/metrics.py. bias = sum(yhat) / sum(y) (1.0 = unbiased). share = a group's share
of the total absolute error. Output (csv + png each) in pipeline/datasets/<dataset>/results/error_analysis/:
  overall.csv / .png            overall WAPE, bias, MAE (+ policy NSC 3:1), then the same per calendar month
                                (split = test; split = val rows added when the val predictions exist)
  by_<dim>.csv / .png           WAPE, bias, share of absolute error for every dimension of the dataset (see above;
                                volume_tier = quartiles of the series' mean y on the test window)
  top20_series.csv / .png       the 20 series with the largest absolute error (+ the dataset's label columns)
  daily_total.csv / .png        total daily y vs total daily yhat, summed over all series
  policy_coverage_by_month.csv / .png   policy 3:1 (q = k * yhat, k from the val k-scan): share of rows with y <= q,
                                plain and weighted by yhat
  model_months.csv / .png       per calendar month, wkmean4 vs xgb: WAPE, bias and the ratio WAPE(wkmean4) / WAPE(xgb),
                                val and test side by side. Test from model_test_yhat.parquet; val from
                                preds/<prefix>_wkmean4_val.parquet and _xgb_val.parquet on the rows both have
                                (val is skipped silently if either file is missing)
  worst10_days.csv              the 10 test days with the largest absolute error (sum of |y - yhat| over the rows of
                                the day): date, weekday, total y, total yhat, bias, WAPE, holiday flag (any row with
                                is_holiday, and the share of rows); also printed
  Cross-model comparison (every point-forecast model of model_test_yhat.parquet, quantile columns xgbq* left out;
  order: xgb first, then by test WAPE, baselines last; same headline rows and the same groups as above):
  models_by_group.csv           long format: split, dimension, group, model, n_rows, WAPE, bias, share_abs_error (within
                                that model's total), ratio_vs_xgb (WAPE of the model / WAPE of xgb in the same group).
                                Test: month, dow, holiday (m5: event), volume_tier (the tiers of by_volume_tier) and the
                                group dimension (favorita: the 10 families with the largest xgb share of absolute error;
                                m5: all 7 departments). Val: month, from preds/<prefix>_<model>_val.parquet on the valid
                                rows all models share (a missing val file gives a WARNING and that model is left out of
                                the val part; with no xgb val file the val part is skipped)
  models_by_group_ratio.png     one heatmap per dimension (models x groups, cell = ratio_vs_xgb, diverging, centre 1),
                                the val-month panel next to the test-month panel
  models_residual_corr.csv/.png Pearson correlation of the residuals y - yhat between all model pairs (test headline rows)
  models_worst10_days.csv       WAPE and bias of every model on each of the 10 days of worst10_days.csv
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # no display needed
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from pipeline import paths
from pipeline.benchmark.stock_kscan import weighted_coverage
from pipeline.data_prep import metrics

POLICY_Q = "q_3to1"                 # the policy's stock at 3:1 (method B, q = k * yhat)
BASELINES = ["naive14", "wkmean4"]           # listed last in the cross-model comparison
DOW_ORDER = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
TIER_ORDER = ["Q1 (lowest volume)", "Q2", "Q3", "Q4 (highest volume)"]
BLUE, ORANGE, GREEN, GREY = "#4C78A8", "#E8833A", "#54A24B", "#888888"
M5_EVENT_COLS = ["event_Cultural", "event_National", "event_Religious", "event_Sporting"]


# ---------- per-dataset spec ----------
def _raw_favorita(feats):
    return {"is_holiday": feats["is_holiday"].to_numpy(), "onpromotion": feats["onpromotion"].to_numpy(float)}


def _labels_favorita(d):
    d["holiday"] = np.where(d["is_holiday"] > 0, "holiday", "no holiday")
    d["promo"] = np.where(d["onpromotion"].isna(), "unknown", np.where(d["onpromotion"] > 0, "on", "off"))


def _raw_m5(feats):
    events = feats[M5_EVENT_COLS].to_numpy(float)
    return {"is_holiday": (events > 0).any(axis=1).astype(int),          # M5 has no holiday column: any event flag
            "snap": feats["snap"].to_numpy()}


def _labels_m5(d):
    d["event"] = np.where(d["is_holiday"] > 0, "event", "no event")
    d["snap_label"] = np.where(d["snap"] > 0, "snap day", "no snap day")


SPECS = {
    "favorita": {
        "meta_cols": ["store_nbr", "family"],                  # series_meta.csv columns used (besides series_id)
        "feature_cols": ["is_holiday", "onpromotion"],         # features_test.parquet columns used (besides dow)
        "raw": _raw_favorita, "labels": _labels_favorita,
        "dims": {"family": "family", "store": "store_nbr", "dow": "dow", "holiday": "holiday", "promo": "promo",
                 "volume_tier": "volume_tier", "month": "month"},       # by_<name>.csv -> column of d
        "ordered": {"dow", "holiday", "promo", "volume_tier", "month"},  # bar charts keep the natural order
        "policy_k": 1.10,                                      # k of the policy at 3:1 (q = k * yhat)
        "series_cols": ["store_nbr", "family"],                # label columns of top20_series
        "group_dim": "family", "group_top": 10, "group_label": "families",   # cross-model group dimension
        "flag_dim": "holiday", "flag_order": ["no holiday", "holiday"],
        "cross_dims": ["month", "dow", "holiday", "volume_tier", "family"],
    },
    "m5": {
        "meta_cols": ["store_id", "state_id", "item_id", "dept_id", "cat_id"],
        "feature_cols": ["snap"] + M5_EVENT_COLS,
        "raw": _raw_m5, "labels": _labels_m5,
        "dims": {"category": "cat_id", "dept": "dept_id", "store": "store_id", "state": "state_id", "dow": "dow",
                 "event": "event", "snap": "snap_label", "volume_tier": "volume_tier", "month": "month"},
        "ordered": {"dow", "event", "snap", "volume_tier", "month"},
        "policy_k": 1.50,
        "series_cols": ["store_id", "item_id"],
        "group_dim": "dept", "group_top": None, "group_label": "departments",
        "flag_dim": "event", "flag_order": ["no event", "event"],
        "cross_dims": ["month", "dow", "event", "volume_tier", "dept"],
    },
}


# ---------- loading ----------
def need(df, cols, name):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SystemExit(f"{name}: missing columns {missing}; it has {list(df.columns)}")


def load(folder, spec):
    def read(name, reader, **kw):
        p = folder / name
        if not p.exists():
            raise SystemExit(f"missing {p}; run final_test.py first")
        return reader(p, **kw)

    pol = read("policy_test_preds.parquet", pd.read_parquet)
    need(pol, ["series_id", "date", "y", "yhat", POLICY_Q, "in_baseline"], "policy_test_preds.parquet")
    feats = read("features_test.parquet", pd.read_parquet)
    need(feats, ["series_id", "date", "dow"] + spec["feature_cols"], "features_test.parquet")
    meta = read("series_meta.csv", pd.read_csv, dtype=str)
    need(meta, ["series_id"] + spec["meta_cols"], "series_meta.csv")
    wide = read("model_test_yhat.parquet", pd.read_parquet, columns=["series_id", "date", "xgb", "wkmean4"])
    for name, d in [("features_test.parquet", feats), ("model_test_yhat.parquet", wide)]:     # same rows, same order
        if len(d) != len(pol) or not (d["series_id"].astype(str).to_numpy() == pol["series_id"].astype(str).to_numpy()).all() \
                or not (d["date"].to_numpy() == pol["date"].to_numpy()).all():
            raise SystemExit(f"{name} and policy_test_preds.parquet are not the same rows in the same order")
    diff = float(np.abs(wide["xgb"].to_numpy(float) - pol["yhat"].to_numpy(float)).max())
    if diff > 1e-4:
        print(f"WARNING: model_test_yhat.xgb differs from the policy yhat by up to {diff:.3g}")

    d = pd.DataFrame({"series_id": pol["series_id"].astype(str).to_numpy(), "date": pd.to_datetime(pol["date"]).to_numpy(),
                      "y": pol["y"].to_numpy(float), "yhat": pol["yhat"].to_numpy(float), "q": pol[POLICY_Q].to_numpy(float),
                      "wk": wide["wkmean4"].to_numpy(float),
                      "head": pol["in_baseline"].to_numpy(bool),
                      **spec["raw"](feats),
                      "dow": feats["dow"].to_numpy()})
    d = d.merge(meta[["series_id"] + spec["meta_cols"]], on="series_id", how="left", validate="many_to_one")
    if d[spec["meta_cols"]].isna().any().any():
        raise SystemExit("series_meta.csv does not cover every series_id of the test rows")
    d = d[d["head"]].drop(columns="head").reset_index(drop=True)
    d["month"] = d["date"].dt.to_period("M").astype(str)
    spec["labels"](d)
    d["dow"] = d["dow"].astype(int).map(dict(enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])))
    tiers = pd.qcut(d.groupby("series_id")["y"].mean(), 4, labels=["Q1 (lowest volume)", "Q2", "Q3", "Q4 (highest volume)"])
    d["volume_tier"] = d["series_id"].map(tiers.astype(str))
    return d


def load_val(dataset):
    """Val bias etc. per month of the xgb val predictions, or None if the file is not there."""
    p = paths.preds(dataset) / f"{dataset.split('_')[0]}_xgb_val.parquet"
    if not p.exists():
        return None
    v = pd.read_parquet(p, columns=["date", "y", "yhat", "valid", "in_baseline"])
    v = v[v["valid"] & v["in_baseline"]]
    return pd.DataFrame({"date": pd.to_datetime(v["date"]).to_numpy(), "y": v["y"].to_numpy(float),
                         "yhat": v["yhat"].to_numpy(float)}).assign(month=lambda x: x["date"].dt.to_period("M").astype(str))


def load_val_pair(dataset):
    """xgb and wkmean4 val predictions on the rows both have (valid headline rows), or None if a file is missing."""
    ds = dataset.split("_")[0]
    px, pw = paths.preds(ds) / f"{ds}_xgb_val.parquet", paths.preds(ds) / f"{ds}_wkmean4_val.parquet"
    if not (px.exists() and pw.exists()):
        return None
    x = pd.read_parquet(px, columns=["series_id", "date", "y", "yhat", "valid", "in_baseline"])
    x = x[x["valid"] & x["in_baseline"]]
    w = pd.read_parquet(pw, columns=["series_id", "date", "yhat", "valid"])
    w = w[w["valid"]]
    key = lambda f: {"series_id": f["series_id"].astype(str).to_numpy(), "date": pd.to_datetime(f["date"]).to_numpy()}
    m = pd.DataFrame({**key(x), "y": x["y"].to_numpy(float), "xgb": x["yhat"].to_numpy(float)}).merge(
        pd.DataFrame({**key(w), "wk": w["yhat"].to_numpy(float)}), on=["series_id", "date"], how="inner", validate="one_to_one")
    if len(m) != len(x):
        print(f"WARNING: val: only {len(m):,} of {len(x):,} xgb headline rows have a wkmean4 prediction")
    m["month"] = m["date"].dt.to_period("M").astype(str)
    return m


# ---------- tables ----------
def stats(g, total_abs):
    y, yh = g["y"].to_numpy(float), g["yhat"].to_numpy(float)
    ae = float(np.abs(y - yh).sum())
    ok = y.sum() > 0
    return pd.Series({"n_rows": len(g), "units": y.sum(), "WAPE": metrics.wape(y, yh) if ok else np.nan,
                      "bias": yh.sum() / y.sum() if ok else np.nan, "MAE": metrics.mae(y, yh),
                      "abs_error": ae, "share_abs_error": ae / total_abs if total_abs else np.nan})


def breakdown(d, by):
    total = float(np.abs(d["y"] - d["yhat"]).sum())
    cols = by if isinstance(by, list) else [by]
    out = d.groupby(cols, observed=True).apply(lambda g: stats(g, total), include_groups=False).reset_index()
    return out


# ---------- plots ----------
def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def bars(tab, key, title, path, top=25, keep_order=False):
    t = tab if keep_order or len(tab) <= top else tab.sort_values("share_abs_error", ascending=False).head(top)
    t = t.reset_index(drop=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, max(3.2, 0.3 * len(t) + 1.6)), sharey=True)
    for ax, col, color, lab in [(axes[0], "WAPE", BLUE, "WAPE"), (axes[1], "bias", ORANGE, "bias = sum(yhat) / sum(y)"),
                                (axes[2], "share_abs_error", GREEN, "share of total absolute error")]:
        ax.barh(t[key].astype(str), t[col], color=color)
        ax.set_xlabel(lab)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#e5e5e5", lw=0.8)
    axes[1].axvline(1.0, color=GREY, ls="--", lw=1)
    axes[0].invert_yaxis()
    note = f" (top {top} by share of absolute error)" if (not keep_order and len(tab) > top) else ""
    fig.suptitle(f"xgb on the test window, headline rows: by {title}{note}", fontsize=11)
    save(fig, path)


def plot_overall(tab, path, overall):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    order = list(tab["month"])
    colors = [BLUE if s == "test" else GREY for s in tab["split"]]
    axes[0].bar(range(len(tab)), tab["WAPE"], color=colors)
    axes[0].set_ylabel("WAPE")
    axes[1].plot(range(len(tab)), tab["bias"], "o-", color=ORANGE)
    axes[1].axhline(1.0, color=GREY, ls="--", lw=1)
    axes[1].set_ylabel("bias = sum(yhat) / sum(y)")
    axes[1].set_xticks(range(len(tab)), order, rotation=45, ha="right")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    fig.suptitle(f"xgb by month (blue = test, grey = val)   overall test: WAPE {overall['WAPE']:.4f}, "
                 f"bias {overall['bias']:.3f}, MAE {overall['MAE']:.2f}", fontsize=10)
    save(fig, path)


def plot_series(top, path):
    t = top.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh([f"{r.series_id}" for r in t.itertuples()], t["share_abs_error"], color=GREEN)
    for i, r in enumerate(t.itertuples()):
        ax.text(r.share_abs_error, i, f"  WAPE {r.WAPE:.2f}, bias {r.bias:.2f}", va="center", fontsize=7)
    ax.set_xlabel("share of total absolute error")
    ax.set_title("Top 20 series by absolute-error contribution (xgb, test window)", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, path)


def plot_daily(daily, path):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(daily["date"], daily["y"], color=BLUE, lw=1.4, label="y (actual)")
    ax.plot(daily["date"], daily["yhat"], color=ORANGE, lw=1.4, label="yhat (xgb)")
    ax.set_ylabel("units, summed over all series")
    ax.set_title("Total daily sales vs forecast over the test window (headline rows)", fontsize=11)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    save(fig, path)


def plot_coverage(cov, path, k):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(cov["month"], cov["coverage"], "o-", color=BLUE, label="share of rows with y <= q")
    ax.plot(cov["month"], cov["coverage_w"], "s-", color=ORANGE, label="weighted by yhat")
    ax.axhline(0.75, color=GREY, ls="--", lw=1, label="tau = 0.75 (3:1)")
    ax.set_ylim(0, 1)
    ax.set_title(f"Policy 3:1 coverage by month (q = {k:.2f} * yhat)", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax.tick_params(axis="x", rotation=45)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    save(fig, path)


def month_compare(f, split):
    """Per calendar month: WAPE and bias of wkmean4 and xgb on the same rows, and the WAPE ratio."""
    f = f.dropna(subset=["wk", "xgb"])
    rows = []
    for m, g in f.groupby("month"):
        y, a, b = g["y"].to_numpy(float), g["wk"].to_numpy(float), g["xgb"].to_numpy(float)
        ok = y.sum() > 0
        wa, wb = (metrics.wape(y, a), metrics.wape(y, b)) if ok else (np.nan, np.nan)
        rows.append({"split": split, "month": m, "n_rows": len(g), "WAPE_wkmean4": wa, "WAPE_xgb": wb,
                     "ratio_wkmean4_over_xgb": wa / wb if ok and wb > 0 else np.nan,
                     "bias_wkmean4": a.sum() / y.sum() if ok else np.nan, "bias_xgb": b.sum() / y.sum() if ok else np.nan})
    return pd.DataFrame(rows)


def plot_model_months(tab, path):
    splits = [s for s in ["val", "test"] if (tab["split"] == s).any()]
    fig, axes = plt.subplots(2, len(splits), figsize=(6.5 * len(splits), 7), squeeze=False)
    for j, s in enumerate(splits):
        t = tab[tab["split"] == s].reset_index(drop=True)
        x = np.arange(len(t))
        ax = axes[0, j]
        ax.bar(x - 0.2, t["WAPE_wkmean4"], 0.4, color=GREY, label="wkmean4")
        ax.bar(x + 0.2, t["WAPE_xgb"], 0.4, color=BLUE, label="xgb")
        ax.set_ylabel("WAPE")
        ax.set_title(s, fontsize=11)
        r = ax.twinx()
        r.plot(x, t["ratio_wkmean4_over_xgb"], "o-", color=ORANGE, label="WAPE wkmean4 / WAPE xgb")
        r.axhline(1.0, color=ORANGE, ls=":", lw=1)
        r.set_ylabel("ratio (above 1: xgb is better)")
        if j == 0:
            h1, l1 = ax.get_legend_handles_labels(); h2, l2 = r.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="upper left")
        b = axes[1, j]
        b.plot(x, t["bias_wkmean4"], "o-", color=GREY, label="wkmean4")
        b.plot(x, t["bias_xgb"], "o-", color=BLUE, label="xgb")
        b.axhline(1.0, color=GREY, ls="--", lw=1)
        b.set_ylabel("bias = sum(yhat) / sum(y)")
        if j == 0:
            b.legend(frameon=False, fontsize=8)
        for a_ in (ax, b):
            a_.set_xticks(x, t["month"], rotation=45, ha="right")
            a_.spines[["top"]].set_visible(False)
            a_.grid(axis="y", color="#e5e5e5", lw=0.8)
    fig.suptitle("wkmean4 vs xgb by calendar month, headline rows (val | test)", fontsize=11)
    save(fig, path)


def worst_days(d, n=10):
    total = float(np.abs(d["y"] - d["yhat"]).sum())

    def f(g):
        y, yh = g["y"].to_numpy(float), g["yhat"].to_numpy(float)
        ae = float(np.abs(y - yh).sum())
        return pd.Series({"total_y": y.sum(), "total_yhat": yh.sum(), "bias": yh.sum() / y.sum() if y.sum() > 0 else np.nan,
                          "WAPE": metrics.wape(y, yh) if y.sum() > 0 else np.nan, "abs_error": ae,
                          "share_abs_error": ae / total, "holiday_flag": bool((g["is_holiday"] > 0).any()),
                          "holiday_row_share": float((g["is_holiday"] > 0).mean()), "n_rows": len(g)})
    days = d.groupby("date").apply(f, include_groups=False).reset_index()
    days.insert(1, "weekday", days["date"].dt.day_name())
    return days.sort_values("abs_error", ascending=False).head(n).reset_index(drop=True)


# ---------- cross-model comparison ----------
def load_model_columns(folder, d):
    """d (the xgb headline rows) + one yhat column per point-forecast model, in the same row order.
    Quantile / stocking columns (xgbq*) are left out. Models ordered: xgb, the others by test WAPE, baselines last."""
    wide = pd.read_parquet(folder / "model_test_yhat.parquet")
    pol = pd.read_parquet(folder / "policy_test_preds.parquet", columns=["series_id", "date", "in_baseline"])
    if len(wide) != len(pol) or not (wide["series_id"].astype(str).to_numpy() == pol["series_id"].astype(str).to_numpy()).all() \
            or not (wide["date"].to_numpy() == pol["date"].to_numpy()).all():
        raise SystemExit("model_test_yhat.parquet and policy_test_preds.parquet are not the same rows in the same order")
    w = wide[pol["in_baseline"].to_numpy(bool)].reset_index(drop=True)          # the same headline mask as load()
    if len(w) != len(d) or not (w["series_id"].astype(str).to_numpy() == d["series_id"].to_numpy()).all() \
            or not (pd.to_datetime(w["date"]).to_numpy() == d["date"].to_numpy()).all():
        raise SystemExit("model_test_yhat.parquet headline rows do not match the rows used above")
    cols = [c for c in w.columns if c not in ("series_id", "date") and not c.startswith("xgbq")]
    if "xgb" not in cols:
        raise SystemExit(f"model_test_yhat.parquet has no xgb column; it has {list(w.columns)}")
    m = pd.concat([d, w[cols].astype(float).add_prefix("yhat_")], axis=1)
    bad = m[[f"yhat_{c}" for c in cols]].isna().any(axis=1)
    if bad.any():
        print(f"WARNING: {int(bad.sum()):,} headline rows have a missing model prediction and are left out of the cross-model comparison")
        m = m[~bad].reset_index(drop=True)
    wape = {c: metrics.wape(m["y"], m[f"yhat_{c}"]) for c in cols}
    others = sorted([c for c in cols if c != "xgb" and c not in BASELINES], key=wape.get)
    models = ["xgb"] + others + sorted([c for c in cols if c in BASELINES], key=wape.get)
    return m, models


def load_val_models(ds, models):
    """Val predictions of the models on the valid headline rows ALL of them share: (frame, models used) or (None, [])."""
    merged, used = None, []
    for tag in models:
        p = paths.preds(ds) / f"{ds}_{tag}_val.parquet"
        if not p.exists():
            print(f"WARNING: val predictions of '{tag}' not found ({p.name}); it is left out of the val comparison")
            continue
        f = pd.read_parquet(p)
        f = f[f["valid"] & f["in_baseline"]] if "in_baseline" in f.columns else f[f["valid"]]
        k = pd.DataFrame({"series_id": f["series_id"].astype(str).to_numpy(), "date": pd.to_datetime(f["date"]).to_numpy(),
                          f"yhat_{tag}": f["yhat"].to_numpy(float)})
        if merged is None:
            k["y"] = f["y"].to_numpy(float)
            merged = k
        else:
            merged = merged.merge(k, on=["series_id", "date"], how="inner", validate="one_to_one")
        used.append(tag)
    if merged is None or "xgb" not in used:
        print("WARNING: no val xgb predictions; the val part of the cross-model comparison is skipped")
        return None, []
    merged["month"] = merged["date"].dt.to_period("M").astype(str)
    print(f"val comparison: {len(used)} models on {len(merged):,} shared valid rows")
    return merged, used


def model_group_table(frame, models, dims, split):
    """Long table: for every model and every (dimension, column, groups): n_rows, WAPE, bias, share of that model's own
    absolute error, and ratio_vs_xgb."""
    rows = []
    for model in models:
        fr = frame.assign(yhat=frame[f"yhat_{model}"].to_numpy())
        for dim, col, order in dims:
            t = breakdown(fr, col)
            t[col] = t[col].astype(str)
            t = t[t[col].isin(order)]
            for r in t.itertuples():
                rows.append({"split": split, "dimension": dim, "group": getattr(r, col), "model": model,
                             "n_rows": int(r.n_rows), "WAPE": r.WAPE, "bias": r.bias, "share_abs_error": r.share_abs_error})
    tab = pd.DataFrame(rows)
    ref = tab[tab["model"] == "xgb"].set_index(["split", "dimension", "group"])["WAPE"]
    tab["ratio_vs_xgb"] = tab["WAPE"].to_numpy() / ref.reindex(pd.MultiIndex.from_frame(tab[["split", "dimension", "group"]])).to_numpy()
    return tab


def plot_ratio_heatmaps(tab, orders, models, path, cross_dims):
    panels = [("test", "month"), ("val", "month")] + [("test", dm) for dm in cross_dims if dm != "month"]
    panels = [pn for pn in panels if ((tab["split"] == pn[0]) & (tab["dimension"] == pn[1])).any()]
    vals = tab["ratio_vs_xgb"].to_numpy(float)
    vals = vals[np.isfinite(vals)]
    norm = TwoSlopeNorm(vcenter=1.0, vmin=float(np.clip(min(vals.min(), 0.9), 0.5, 0.99)),
                        vmax=float(np.clip(max(vals.max(), 1.1), 1.01, 2.0)))
    fig, axes = plt.subplots(3, 2, figsize=(16, 3 * (0.42 * len(models) + 2.2)), squeeze=False, constrained_layout=True)
    im = None
    for ax, (split, dim) in zip(axes.ravel(), panels):
        groups = orders[(split, dim)]
        t = tab[(tab["split"] == split) & (tab["dimension"] == dim)]
        mat = t.pivot(index="model", columns="group", values="ratio_vs_xgb").reindex(index=[m for m in models if m in set(t["model"])],
                                                                                    columns=groups)
        im = ax.imshow(mat.to_numpy(float), cmap="RdBu_r", norm=norm, aspect="auto")
        ax.set_xticks(range(len(groups)), groups, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(mat.index)), mat.index, fontsize=8)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat.iat[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
        ax.set_title(f"{dim} ({split})", fontsize=10)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    if im is not None:
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.5, label="WAPE of model / WAPE of xgb (above 1: worse than xgb)")
    fig.suptitle("Error pattern of every model relative to xgb, by group (headline rows)", fontsize=12)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_corr(corr, path):
    n = len(corr)
    fig, ax = plt.subplots(figsize=(0.75 * n + 3, 0.7 * n + 2))
    im = ax.imshow(corr.to_numpy(), cmap="Blues", vmin=min(0.0, float(np.nanmin(corr.to_numpy()))), vmax=1.0)
    ax.set_xticks(range(n), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(n), corr.index)
    for i in range(n):
        for j in range(n):
            v = corr.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.75 else "black")
    fig.colorbar(im, ax=ax, label="Pearson correlation of residuals (y - yhat)")
    ax.set_title("Do the models fail in the same places? (test, headline rows)", fontsize=11)
    save(fig, path)


def model_day_table(m, models, dates):
    rows = []
    for date in dates:
        g = m[m["date"] == date]
        y = g["y"].to_numpy(float)
        for model in models:
            yh = g[f"yhat_{model}"].to_numpy(float)
            rows.append({"date": date, "weekday": pd.Timestamp(date).day_name(), "model": model, "total_y": y.sum(),
                         "total_yhat": yh.sum(), "WAPE": metrics.wape(y, yh) if y.sum() > 0 else np.nan,
                         "bias": yh.sum() / y.sum() if y.sum() > 0 else np.nan})
    return pd.DataFrame(rows)


# ---------- main ----------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Error overview of the live model on the test window.")
    ap.add_argument("--dataset", default="favorita")
    args = ap.parse_args(argv)
    ds = args.dataset.split("_")[0]
    if ds not in SPECS:
        raise SystemExit(f"no spec for dataset '{ds}'; add it to SPECS (known: {sorted(SPECS)})")
    spec = SPECS[ds]
    folder = paths.FINAL_MODELS / ds
    out = paths.results(ds) / "error_analysis"
    out.mkdir(parents=True, exist_ok=True)

    d = load(folder, spec)
    val = load_val(ds)
    print(f"{len(d):,} headline rows, {d['series_id'].nunique()} series, {d['date'].min().date()} .. {d['date'].max().date()}")

    # 1. overall + monthly (+ val bias per month)
    total = float(np.abs(d["y"] - d["yhat"]).sum())
    ov = stats(d, total)
    ov["NSC_3to1_policy"] = metrics.nsc(d["y"], d["q"], 3, 1)
    monthly = breakdown(d, "month").assign(split="test")
    if val is not None:
        vt = float(np.abs(val["y"] - val["yhat"]).sum())
        vm = val.groupby("month").apply(lambda g: stats(g, vt), include_groups=False).reset_index().assign(split="val")
        monthly = pd.concat([vm, monthly], ignore_index=True)
    monthly = monthly[["split", "month", "n_rows", "units", "WAPE", "bias", "MAE", "abs_error", "share_abs_error"]]
    overall = pd.concat([pd.DataFrame([{"split": "test", "month": "ALL", **ov.to_dict()}]), monthly], ignore_index=True)
    overall.to_csv(out / "overall.csv", index=False)
    plot_overall(monthly, out / "overall.png", ov)

    # 2. breakdowns
    dims = spec["dims"]
    ordered = spec["ordered"]
    tables = {}
    for name, col in dims.items():
        t = breakdown(d, col).rename(columns={col: name})
        if name == "dow":
            t = t.set_index("dow").loc[["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]].reset_index()
        t.to_csv(out / f"by_{name}.csv", index=False)
        bars(t, name, name, out / f"by_{name}.png", keep_order=name in ordered)
        tables[name] = t

    # 3. top 20 series
    s = breakdown(d, ["series_id"] + spec["series_cols"]).sort_values("abs_error", ascending=False).head(20)
    s = s[["series_id"] + spec["series_cols"] + ["WAPE", "bias", "abs_error", "share_abs_error", "units", "n_rows"]]
    s.to_csv(out / "top20_series.csv", index=False)
    plot_series(s.reset_index(drop=True), out / "top20_series.png")

    # 4. daily totals
    daily = d.groupby("date", as_index=False)[["y", "yhat"]].sum()
    daily.to_csv(out / "daily_total.csv", index=False)
    plot_daily(daily, out / "daily_total.png")

    # 5. policy coverage by month
    pos = d["yhat"] > 0
    k = float((d.loc[pos, "q"] / d.loc[pos, "yhat"]).median())
    if abs(k - spec["policy_k"]) > 0.005:
        print(f"WARNING: the policy's k at 3:1 is {k:.3f} (q / yhat), not {spec['policy_k']}")
    rows = []
    for m, g in d.groupby("month"):
        y, yh, q = g["y"].to_numpy(float), g["yhat"].to_numpy(float), g["q"].to_numpy(float)
        rows.append({"month": m, "k": k, "n_rows": len(g), "coverage": float(np.mean(y <= q)),
                     "coverage_w": weighted_coverage(y, yh, q), "NSC_3to1": metrics.nsc(y, q, 3, 1)})
    cov = pd.DataFrame(rows)
    cov.to_csv(out / "policy_coverage_by_month.csv", index=False)
    plot_coverage(cov, out / "policy_coverage_by_month.png", k)

    # 6. wkmean4 vs xgb per month, val and test
    parts = []
    vp = load_val_pair(ds)
    if vp is not None:
        parts.append(month_compare(vp, "val"))
    parts.append(month_compare(d.assign(xgb=d["yhat"]), "test"))
    mm = pd.concat(parts, ignore_index=True)
    mm.to_csv(out / "model_months.csv", index=False)
    plot_model_months(mm, out / "model_months.png")

    # 7. worst 10 test days
    wd = worst_days(d)
    wd.to_csv(out / "worst10_days.csv", index=False)

    # 8. cross-model comparison
    m, models = load_model_columns(folder, d)
    print(f"\ncross-model comparison, test: {len(models)} models included: {', '.join(models)}  "
          f"(xgbq* columns excluded; {len(m):,} headline rows)")
    gdim, cross = spec["group_dim"], spec["cross_dims"]
    gcol = dims[gdim]
    grp = list(breakdown(m.assign(yhat=m["yhat_xgb"]), gcol).sort_values("share_abs_error", ascending=False)[gcol])[:spec["group_top"]]
    fixed = {"month": sorted(m["month"].unique()), "dow": DOW_ORDER, "volume_tier": TIER_ORDER,
             spec["flag_dim"]: spec["flag_order"], gdim: grp}
    orders = {("test", dim): fixed[dim] for dim in cross}
    cdims = [(dim, dims[dim], orders[("test", dim)]) for dim in cross]
    long = model_group_table(m, models, cdims, "test")
    vm, vmodels = load_val_models(ds, models)
    if vm is not None:
        orders[("val", "month")] = sorted(vm["month"].unique())
        long = pd.concat([long, model_group_table(vm, vmodels, [("month", "month", orders[("val", "month")])], "val")], ignore_index=True)
    long.to_csv(out / "models_by_group.csv", index=False)
    plot_ratio_heatmaps(long, orders, models, out / "models_by_group_ratio.png", cross)

    resid = pd.DataFrame({mod: m["y"] - m[f"yhat_{mod}"] for mod in models})
    corr = resid.corr(method="pearson")
    corr.to_csv(out / "models_residual_corr.csv")
    plot_corr(corr, out / "models_residual_corr.png")

    model_day_table(m, models, list(wd["date"])).to_csv(out / "models_worst10_days.csv", index=False)

    # console
    print(f"\nOverall (xgb, test window, headline rows): WAPE {ov['WAPE']:.4f} | bias {ov['bias']:.4f} | MAE {ov['MAE']:.3f} | "
          f"policy NSC 3:1 {ov['NSC_3to1_policy']:.4f} | {int(ov['n_rows']):,} rows, {ov['units']:,.0f} units")
    print("\nBy month:")
    print(monthly[["split", "month", "WAPE", "bias", "MAE"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    fam = tables[gdim].sort_values("abs_error", ascending=False).head(10)
    print(f"\n10 worst {spec['group_label']} (largest share of the total absolute error):")
    print(fam[[gdim, "WAPE", "bias", "share_abs_error", "n_rows"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nwkmean4 vs xgb per month (ratio = WAPE wkmean4 / WAPE xgb):")
    print(mm[["split", "month", "WAPE_wkmean4", "WAPE_xgb", "ratio_wkmean4_over_xgb", "bias_wkmean4", "bias_xgb"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n10 worst test days by absolute error:")
    print(wd[["date", "weekday", "total_y", "total_yhat", "bias", "WAPE", "share_abs_error", "holiday_flag", "holiday_row_share"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    for (split, dim), groups in orders.items():
        piv = long[(long["split"] == split) & (long["dimension"] == dim)].pivot(index="group", columns="model", values="WAPE")
        piv = piv.reindex(index=groups, columns=[c for c in models if c in piv.columns])
        print(f"\nWAPE by {dim} ({split}), rows = group, columns = model:")
        print(piv.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\nResidual correlation between models (test headline rows):")
    print(corr.round(2).to_string())
    print(f"\nwrote {len(list(out.glob('*.csv')))} csv and {len(list(out.glob('*.png')))} png files to {out}")


if __name__ == "__main__":
    main()
