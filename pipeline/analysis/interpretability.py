"""Analysis F (interpretability): what do the models rely on, and how do inputs move the forecast?

Three parts, all on VAL rows (headline rows: valid with lag_14); test rows are never read.
  importance    built-in importances of every tree model side by side (dt, rf, ada, xgb), from the
                <prefix>_<model>_importance.csv files train.py wrote; each model's column is normalised to sum 1,
                then summed per feature group. RF/DT/Ada = impurity (variance) reduction, XGBoost = gain.
                No fitting.
  permutation   permutation importance of the live model (final_models/<dataset>/xgb.joblib, fitted on train only):
                shuffle one feature (or a whole feature group, rows shuffled together) on a fixed sample of val rows,
                and measure how much WAPE rises. Model-agnostic, so it checks the built-in importances, which are
                known to favour features with many distinct values.
  pdp           partial dependence of the live model: set one input to each grid value on every sampled row,
                keep everything else as it is, and average the forecast (the model's average response to that input).

Run from the repo root (permutation runs in pieces with --jobs START:STOP, then --part permutation --summarize):
  python -m pipeline.analysis.interpretability --dataset m5 --part importance
  python -m pipeline.analysis.interpretability --dataset m5 --part permutation [--jobs 0:15]
  python -m pipeline.analysis.interpretability --dataset m5 --part permutation --summarize
  python -m pipeline.analysis.interpretability --dataset m5 --part pdp
Output in pipeline/datasets/<dataset>/results/interpretability/.
"""
import argparse
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipeline import paths
from pipeline.analysis.ablation import CALENDAR, GROUPS, LAGS, MEMORY, ROLLING
from pipeline.benchmark_m5 import final_test as FT
from pipeline.data_prep import metrics

SEED = 42
N_ROWS = 50_000                       # val headline rows sampled once (seed 42); the same rows for every shuffle
REPEATS = 3                           # shuffles per feature; the mean rise in WAPE is reported
MODELS = ["dt", "rf", "ada", "xgb"]   # the tree models with built-in importances (hgb has none)
PDP = {"favorita": {"onpromotion": "quantiles", "dow": list(range(7)), "day_of_month": list(range(1, 32)),
                    "roll_mean_14_28": "quantiles"},
       "m5": {"price_chg_4w": [-0.3, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.3], "snap": [0, 1],
              "dow": list(range(7)), "roll_mean_14_28": "quantiles"}}
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
BLUE, ORANGE, GREY = "#4C78A8", "#E8833A", "#888888"


def groups(ds):
    g = GROUPS[f"{ds}_v1"]
    return {"lags": LAGS, "rolling": ROLLING, "memory": MEMORY, "calendar": CALENDAR,
            "known in advance": g["known"], "static labels": g["static"], "aggregates": g["aggregates"]}


def out_dir(ds):
    d = paths.results(ds) / "interpretability"
    d.mkdir(exist_ok=True)
    return d


def load_rows(ds):
    b = joblib.load(paths.FINAL_MODELS / ds / "xgb.joblib")
    df = pd.read_parquet(paths.features(ds) / f"{ds}_features_v1.parquet", filters=[("split", "==", "val")])
    df = df[df["valid"] & df["lag_14"].notna()]
    return b, df.sample(min(N_ROWS, len(df)), random_state=SEED).reset_index(drop=True)


def wape(y, p):
    return metrics.wape(y, p)


# ---------- importance ----------
def importance(ds):
    tabs = []
    for m in MODELS:
        p = paths.results(ds) / f"{ds}_{m}_importance.csv"
        if p.exists():
            t = pd.read_csv(p).set_index("feature")["importance"]
            tabs.append((t / t.sum()).rename(m))
    imp = pd.concat(tabs, axis=1).fillna(0.0)
    fg = {f: g for g, fs in groups(ds).items() for f in fs}
    imp = imp.loc[imp.mean(axis=1).sort_values(ascending=False).index]
    grp = imp.groupby(imp.index.map(fg)).sum().loc[list(groups(ds))]
    imp.round(4).to_csv(out_dir(ds) / "importance_by_feature.csv")
    grp.round(4).to_csv(out_dir(ds) / "importance_by_group.csv")
    top = imp.head(15)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.6, 1]})
    for a, data, title in [(ax[0], top, "15 most important features (share of each model's total)"),
                           (ax[1], grp, "by feature group")]:
        im = a.imshow(data.to_numpy(), cmap="Blues", aspect="auto", vmin=0)
        a.set_xticks(range(data.shape[1]), data.columns)
        a.set_yticks(range(data.shape[0]), data.index)
        for (i, j), v in np.ndenumerate(data.to_numpy()):
            a.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.3 else "black")
        a.set_title(title, fontsize=10)
    fig.suptitle(f"{ds}: built-in importances (RF/DT/Ada: impurity reduction, XGBoost: gain), val-tuned winners")
    fig.tight_layout()
    fig.savefig(out_dir(ds) / "importance_compare.png", dpi=150)
    plt.close(fig)
    print(grp.round(3).to_string())
    print(imp.head(10).round(3).to_string())


# ---------- permutation ----------
def perm_jobs(ds, feats):
    return [("feature", f, [f]) for f in feats] + [("group", g, cols) for g, cols in groups(ds).items()]


def permutation(ds, jobs):
    b, rows = load_rows(ds)
    y = rows["y"].to_numpy(float)
    base = wape(y, FT.predict(b, rows))
    todo = perm_jobs(ds, b["features"])
    lo, hi = (int(x) for x in jobs.split(":")) if jobs else (0, len(todo))
    log = out_dir(ds) / "permutation_log.csv"
    print(f"{ds}: {len(rows):,} val rows, base WAPE {base:.4f}, jobs {lo}:{min(hi, len(todo))} of {len(todo)}")
    for kind, name, cols in todo[lo:hi]:
        rises = []
        for r in range(REPEATS):
            perm = np.random.default_rng(SEED + r).permutation(len(rows))
            x = rows.copy()
            for c in cols:                              # a group: the same row order for all its columns
                x[c] = rows[c].iloc[perm].set_axis(rows.index)
            rises.append(wape(y, FT.predict(b, x)) - base)
        row = {"kind": kind, "name": name, "n_cols": len(cols), "base_WAPE": base,
               "rise_mean": float(np.mean(rises)), "rise_std": float(np.std(rises)), "repeats": REPEATS}
        pd.DataFrame([row]).to_csv(log, mode="a", header=not log.exists(), index=False)
        print(f"  {kind:7s} {name:22s} WAPE +{row['rise_mean']:.4f} (sd {row['rise_std']:.4f})")


def summarize(ds):
    log = pd.read_csv(out_dir(ds) / "permutation_log.csv").drop_duplicates(["kind", "name"], keep="last")
    log = log.sort_values("rise_mean", ascending=False)
    log.to_csv(out_dir(ds) / "permutation_importance.csv", index=False)
    f, g = log[log["kind"] == "feature"].head(15), log[log["kind"] == "group"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    for a, d, title, col in [(ax[0], f, "15 features with the largest rise", BLUE), (ax[1], g, "feature groups", ORANGE)]:
        d = d.iloc[::-1]
        a.barh(d["name"], d["rise_mean"], xerr=d["rise_std"], color=col)
        a.set_xlabel("rise in val WAPE when shuffled")
        a.set_title(title, fontsize=10)
        a.grid(axis="x", alpha=0.3)
    fig.suptitle(f"{ds}: permutation importance of the live XGBoost (base val WAPE {log['base_WAPE'].iloc[0]:.4f}, "
                 f"{N_ROWS:,} rows, {REPEATS} shuffles)")
    fig.tight_layout()
    fig.savefig(out_dir(ds) / "permutation_importance.png", dpi=150)
    plt.close(fig)
    print(log[["kind", "name", "rise_mean", "rise_std"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


# ---------- partial dependence ----------
def pdp(ds):
    b, rows = load_rows(ds)
    rows = rows.sample(min(20_000, len(rows)), random_state=SEED).reset_index(drop=True)
    curves = []
    for feat, grid in PDP[ds].items():
        if grid == "quantiles":
            grid = sorted(set(np.round(rows[feat].quantile(np.linspace(0.05, 0.95, 10)).to_numpy(), 3)))
        for v in grid:
            x = rows.copy()
            x[feat] = np.asarray(v, dtype=rows[feat].dtype) if rows[feat].dtype.kind in "iuf" else v
            curves.append({"feature": feat, "value": v, "mean_yhat": float(FT.predict(b, x).mean())})
    c = pd.DataFrame(curves)
    c.to_csv(out_dir(ds) / "pdp.csv", index=False)
    base = float(FT.predict(b, rows).mean())
    fig, axes = plt.subplots(1, len(PDP[ds]), figsize=(4 * len(PDP[ds]), 3.6))
    for a, (feat, d) in zip(axes, c.groupby("feature", sort=False)):
        xs = d["value"].to_numpy()
        a.plot(range(len(xs)) if feat == "dow" else xs, d["mean_yhat"], marker="o", color=BLUE)
        if feat == "dow":
            a.set_xticks(range(7), DOW)
        a.axhline(base, ls="--", lw=1, color=GREY)
        a.set_title(feat, fontsize=10)
        a.set_ylabel("average forecast (units)")
        a.grid(alpha=0.3)
    fig.suptitle(f"{ds}: partial dependence of the live XGBoost ({len(rows):,} val rows; dashed = average forecast as is)")
    fig.tight_layout()
    fig.savefig(out_dir(ds) / "pdp.png", dpi=150)
    plt.close(fig)
    print(c.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["favorita", "m5"])
    ap.add_argument("--part", required=True, choices=["importance", "permutation", "pdp"])
    ap.add_argument("--jobs", default=None, help="START:STOP slice of the permutation jobs")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    t = time.time()
    if a.part == "importance":
        importance(a.dataset)
    elif a.part == "pdp":
        pdp(a.dataset)
    elif a.summarize:
        summarize(a.dataset)
    else:
        permutation(a.dataset, a.jobs)
    print(f"done in {time.time() - t:.0f}s")
