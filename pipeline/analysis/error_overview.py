"""Where does the live model (xgb) make its errors on the test window?

Run from the repo root:
  python -m pipeline.analysis.error_overview --dataset favorita

Reads ONLY the files the app reads, from final_models/<dataset>/ (never the raw data, never config.rows("test")):
  policy_test_preds.parquet   series_id, date, y, yhat (xgb), q_1to1, q_3to1, q_9to1, in_baseline
  model_test_yhat.parquet     series_id, date + one yhat column per model (xgb is cross-checked against the policy yhat)
  features_test.parquet       series_id, date + the model features (is_holiday, onpromotion, dow, ...)
  series_meta.csv             series_id, store_nbr, family, city, type, cluster
and, if it exists, pipeline/datasets/<dataset>/preds/<prefix>_xgb_val.parquet for the val bias per month.

Rows: the headline rows (in_baseline: valid rows with lag_14), the rows every score is computed on.
WAPE and NSC come from data_prep/metrics.py. bias = sum(yhat) / sum(y) (1.0 = unbiased). share = a group's share
of the total absolute error. Output (csv + png each) in pipeline/datasets/<dataset>/results/error_analysis/:
  overall.csv / .png            overall WAPE, bias, MAE (+ policy NSC 3:1), then the same per calendar month
                                (split = test; split = val rows added when the val predictions exist)
  by_<dim>.csv / .png           WAPE, bias, share of absolute error by family, store, dow, holiday, promo,
                                volume_tier (quartiles of the series' mean y on the test window), month
  top20_series.csv / .png       the 20 series with the largest absolute error
  daily_total.csv / .png        total daily y vs total daily yhat, summed over all series
  policy_coverage_by_month.csv / .png   policy 3:1 (q = k * yhat, k from the val k-scan): share of rows with y <= q,
                                plain and weighted by yhat
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # no display needed
import matplotlib.pyplot as plt

from pipeline import paths
from pipeline.benchmark.stock_kscan import weighted_coverage
from pipeline.data_prep import metrics

POLICY_Q = "q_3to1"                 # the policy's stock at 3:1 (method B, q = k * yhat)
POLICY_K_EXPECTED = 1.10
BLUE, ORANGE, GREEN, GREY = "#4C78A8", "#E8833A", "#54A24B", "#888888"


# ---------- loading ----------
def need(df, cols, name):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SystemExit(f"{name}: missing columns {missing}; it has {list(df.columns)}")


def load(folder):
    def read(name, reader, **kw):
        p = folder / name
        if not p.exists():
            raise SystemExit(f"missing {p}; run final_test.py first")
        return reader(p, **kw)

    pol = read("policy_test_preds.parquet", pd.read_parquet)
    need(pol, ["series_id", "date", "y", "yhat", POLICY_Q, "in_baseline"], "policy_test_preds.parquet")
    feats = read("features_test.parquet", pd.read_parquet)
    need(feats, ["series_id", "date", "is_holiday", "onpromotion", "dow"], "features_test.parquet")
    meta = read("series_meta.csv", pd.read_csv, dtype=str)
    need(meta, ["series_id", "store_nbr", "family"], "series_meta.csv")
    wide = read("model_test_yhat.parquet", pd.read_parquet, columns=["series_id", "date", "xgb"])
    for name, d in [("features_test.parquet", feats), ("model_test_yhat.parquet", wide)]:     # same rows, same order
        if len(d) != len(pol) or not (d["series_id"].astype(str).to_numpy() == pol["series_id"].astype(str).to_numpy()).all() \
                or not (d["date"].to_numpy() == pol["date"].to_numpy()).all():
            raise SystemExit(f"{name} and policy_test_preds.parquet are not the same rows in the same order")
    diff = float(np.abs(wide["xgb"].to_numpy(float) - pol["yhat"].to_numpy(float)).max())
    if diff > 1e-4:
        print(f"WARNING: model_test_yhat.xgb differs from the policy yhat by up to {diff:.3g}")

    d = pd.DataFrame({"series_id": pol["series_id"].astype(str).to_numpy(), "date": pd.to_datetime(pol["date"]).to_numpy(),
                      "y": pol["y"].to_numpy(float), "yhat": pol["yhat"].to_numpy(float), "q": pol[POLICY_Q].to_numpy(float),
                      "head": pol["in_baseline"].to_numpy(bool),
                      "is_holiday": feats["is_holiday"].to_numpy(), "onpromotion": feats["onpromotion"].to_numpy(float),
                      "dow": feats["dow"].to_numpy()})
    d = d.merge(meta[["series_id", "store_nbr", "family"]], on="series_id", how="left", validate="many_to_one")
    if d["family"].isna().any():
        raise SystemExit("series_meta.csv does not cover every series_id of the test rows")
    d = d[d["head"]].drop(columns="head").reset_index(drop=True)
    d["month"] = d["date"].dt.to_period("M").astype(str)
    d["holiday"] = np.where(d["is_holiday"] > 0, "holiday", "no holiday")
    d["promo"] = np.where(d["onpromotion"].isna(), "unknown", np.where(d["onpromotion"] > 0, "on", "off"))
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


# ---------- main ----------
def main(argv=None):
    ap = argparse.ArgumentParser(description="Error overview of the live model on the test window.")
    ap.add_argument("--dataset", default="favorita")
    args = ap.parse_args(argv)
    ds = args.dataset.split("_")[0]
    folder = paths.FINAL_MODELS / ds
    out = paths.results(ds) / "error_analysis"
    out.mkdir(parents=True, exist_ok=True)

    d = load(folder)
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
    dims = {"family": "family", "store": "store_nbr", "dow": "dow", "holiday": "holiday", "promo": "promo",
            "volume_tier": "volume_tier", "month": "month"}
    ordered = {"dow", "holiday", "promo", "volume_tier", "month"}
    tables = {}
    for name, col in dims.items():
        t = breakdown(d, col).rename(columns={col: name})
        if name == "dow":
            t = t.set_index("dow").loc[["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]].reset_index()
        t.to_csv(out / f"by_{name}.csv", index=False)
        bars(t, name, name, out / f"by_{name}.png", keep_order=name in ordered)
        tables[name] = t

    # 3. top 20 series
    s = breakdown(d, ["series_id", "store_nbr", "family"]).sort_values("abs_error", ascending=False).head(20)
    s = s[["series_id", "store_nbr", "family", "WAPE", "bias", "abs_error", "share_abs_error", "units", "n_rows"]]
    s.to_csv(out / "top20_series.csv", index=False)
    plot_series(s.reset_index(drop=True), out / "top20_series.png")

    # 4. daily totals
    daily = d.groupby("date", as_index=False)[["y", "yhat"]].sum()
    daily.to_csv(out / "daily_total.csv", index=False)
    plot_daily(daily, out / "daily_total.png")

    # 5. policy coverage by month
    pos = d["yhat"] > 0
    k = float((d.loc[pos, "q"] / d.loc[pos, "yhat"]).median())
    if abs(k - POLICY_K_EXPECTED) > 0.005:
        print(f"WARNING: the policy's k at 3:1 is {k:.3f} (q / yhat), not {POLICY_K_EXPECTED}")
    rows = []
    for m, g in d.groupby("month"):
        y, yh, q = g["y"].to_numpy(float), g["yhat"].to_numpy(float), g["q"].to_numpy(float)
        rows.append({"month": m, "k": k, "n_rows": len(g), "coverage": float(np.mean(y <= q)),
                     "coverage_w": weighted_coverage(y, yh, q), "NSC_3to1": metrics.nsc(y, q, 3, 1)})
    cov = pd.DataFrame(rows)
    cov.to_csv(out / "policy_coverage_by_month.csv", index=False)
    plot_coverage(cov, out / "policy_coverage_by_month.png", k)

    # console
    print(f"\nOverall (xgb, test window, headline rows): WAPE {ov['WAPE']:.4f} | bias {ov['bias']:.4f} | MAE {ov['MAE']:.3f} | "
          f"policy NSC 3:1 {ov['NSC_3to1_policy']:.4f} | {int(ov['n_rows']):,} rows, {ov['units']:,.0f} units")
    print("\nBy month:")
    print(monthly[["split", "month", "WAPE", "bias", "MAE"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    fam = tables["family"].sort_values("abs_error", ascending=False).head(10)
    print("\n10 worst families (largest share of the total absolute error):")
    print(fam[["family", "WAPE", "bias", "share_abs_error", "n_rows"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nwrote {len(list(out.glob('*.csv')))} csv and {len(list(out.glob('*.png')))} png files to {out}")


if __name__ == "__main__":
    main()
