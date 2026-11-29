"""Stocking multiplier scan: how much should we stock, as a multiple of the forecast?

For every model with saved val predictions, scan q = k * yhat (k = 0.80 .. 3.00, step 0.02) and find
the k with the lowest NSC at six cost ratios c_u:c_o = 1:1, 2:1, 3:1, 5:1, 9:1, 19:1. With an asymmetric cost the
best stock is a quantile of demand (tau = c_u / (c_u + c_o)), not the mean forecast; k is the simplest
way to move towards it. Reads saved val predictions only: no model fitting, no test rows, and
train.py's outputs are never changed (q in the preds files stays q = yhat).

Run from the repo root:   python -m pipeline.benchmark_m5.stock_kscan [--dataset favorita_v1] [--models xgb hgb rf]
Input:   pipeline/datasets/favorita/preds/<prefix>_<model>_val.parquet  (missing models are skipped)
         rows used: in_baseline & valid (the 255,453 headline rows for favorita_v1)
         pipeline/datasets/favorita/interim/<prefix>_split.parquet (train and val rows only) for the baselines naive14 and
         wkmean4, computed with Team A's own functions (pipeline/data_prep/baselines.py), on val & valid rows where both
         exist (= the headline rows); rows "baseline naive14", "baseline wkmean4" in the outputs
Output (pipeline/datasets/favorita/results/):
         <prefix>_stock_kscan.csv         one row per model and ratio: best k, NSC at k=1
                                          and at best k, relative improvement, coverage
         <prefix>_stock_kscan_curves.csv  model, ratio, k, nsc (the whole scan)
         <prefix>_stock_kscan.png         NSC vs k for xgb, hgb, rf at the six ratios (2 x 3 panels)

NSC = (c_u * sum max(y - q, 0) + c_o * sum max(q - y, 0)) / sum y   (metrics.nsc). No rounding of q.
Coverage: share of rows with y <= q; coverage_w_* weights each row by yhat
(sum(yhat * [y <= q]) / sum(yhat)), so big series count more.
Best k: lowest NSC; ties go to the k closest to 1. edge = True when best k is at the end of the scan
(0.80 or 3.00): the real optimum may lie outside it.
"""
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # no display needed
import matplotlib.pyplot as plt

from pipeline import paths
from pipeline.benchmark_m5 import config
from pipeline.data_prep import baselines as B, metrics    # Team A

MODELS = ["rf", "ctrl_rf", "pca_rf", "dt", "ada", "hgb", "xgb", "ctrl_xgb", "pca_xgb"]
RATIOS = {"1:1": (1, 1), "2:1": (2, 1), "3:1": (3, 1), "5:1": (5, 1), "9:1": (9, 1), "19:1": (19, 1)}
KS = np.round(np.arange(0.80, 3.00 + 1e-9, 0.02), 2)         # 111 values; rounded so 1.00 is exact
EXPECTED_ROWS = {"favorita_v1": 255_453, "m5_v1": 533_344}
PLOT_MODELS = {"xgb": "#4C78A8", "hgb": "#E8833A", "rf": "#54A24B"}   # fixed colour per model


def load(path):
    d = pd.read_parquet(path, columns=["series_id", "date", "y", "yhat", "valid", "in_baseline"])
    d = d[d["in_baseline"] & d["valid"]]
    return d["y"].to_numpy(float), d["yhat"].to_numpy(float), d[["series_id", "date"]]


def load_baselines(prefix):
    """naive14 and wkmean4 from Team A's baselines.py on val & valid rows: {name: (y, yhat, keys)}.
    Test rows are not read (val lags only reach back into train)."""
    path = paths.interim(prefix) / f"{prefix}_split.parquet"
    if not path.exists():
        print(f"skip baselines: {path.name} not found")
        return {}
    df = pd.read_parquet(path, columns=["series_id", "date", "y", "split", "valid"],
                         filters=[("split", "in", ["train", "val"])])
    df = B.baselines(B.add_lags(df))                  # Team A's definitions; drops rows without both
    df = df[(df["split"] == "val") & df["valid"]]
    return {m: (df["y"].to_numpy(float), df[m].to_numpy(float), df[["series_id", "date"]]) for m in ["naive14", "wkmean4"]}


def scan(y, yhat):
    """NSC for every k and ratio: DataFrame with columns ratio, k, nsc."""
    rows = []
    for k in KS:
        q = k * yhat
        for ratio, (cu, co) in RATIOS.items():
            rows.append({"ratio": ratio, "k": k, "nsc": metrics.nsc(y, q, cu, co)})
    return pd.DataFrame(rows)


def best_k(curve):
    # Lowest NSC; among (numerically) equal values the k closest to 1
    tied = curve[np.isclose(curve["nsc"], curve["nsc"].min(), rtol=1e-12, atol=0)]
    return float(tied.loc[(tied["k"] - 1).abs().idxmin(), "k"])


def weighted_coverage(y, yhat, q):
    # Each row weighted by its forecast: the share of forecast volume where the stock covered demand
    return float(np.sum(yhat * (y <= q)) / np.sum(yhat))


def summarise(model, y, yhat, curves):
    out = []
    for ratio, (cu, co) in RATIOS.items():
        c = curves[curves["ratio"] == ratio]
        k = best_k(c)
        nsc1 = float(c.loc[np.isclose(c["k"], 1.0), "nsc"].iloc[0])
        nscb = float(c.loc[np.isclose(c["k"], k), "nsc"].iloc[0])
        out.append({"model": model, "ratio": ratio, "tau": cu / (cu + co), "best_k": k,
                    "nsc_at_k1": nsc1, "nsc_at_best_k": nscb, "rel_improvement": (nsc1 - nscb) / nsc1,
                    "coverage_k1": float(np.mean(y <= yhat)), "coverage_best_k": float(np.mean(y <= k * yhat)),
                    "coverage_w_k1": weighted_coverage(y, yhat, yhat),
                    "coverage_w_best_k": weighted_coverage(y, yhat, k * yhat),
                    "edge": bool(np.isclose(k, KS[0]) or np.isclose(k, KS[-1]))})
    return out


def plot(curves, summary, path, dataset):
    shown = [m for m in PLOT_MODELS if m in set(curves["model"])]
    if not shown:
        print("plot skipped: none of xgb, hgb, rf has preds")
        return
    ncols = 3
    nrows = -(-len(RATIOS) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 4.2 * nrows), squeeze=False)
    axes = axes.ravel()
    for ax, ratio in zip(axes, RATIOS):
        for m in shown:
            c = curves[(curves["model"] == m) & (curves["ratio"] == ratio)]
            s = summary[(summary["model"] == m) & (summary["ratio"] == ratio)].iloc[0]
            ax.plot(c["k"], c["nsc"], color=PLOT_MODELS[m], lw=2, label=m)
            ax.plot(s["best_k"], s["nsc_at_best_k"], "o", ms=8, color=PLOT_MODELS[m],
                    markeredgecolor="white", markeredgewidth=1.5)
        ax.axvline(1.0, color="#888888", ls="--", lw=1)
        tau = RATIOS[ratio][0] / sum(RATIOS[ratio])
        ax.set_title(f"c_u:c_o = {ratio}  (tau = {tau:.2f})", fontsize=10)
        ax.set_xlabel("k  (q = k * yhat)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    for ax in axes[::ncols]:
        ax.set_ylabel("NSC on val headline rows")
    axes[0].legend(frameon=False, fontsize=9)
    for ax in axes[len(RATIOS):]:
        ax.axis("off")
    fig.suptitle(f"Stock multiplier scan, {dataset} (dot = best k, dashed = k = 1)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="favorita_v1")
    ap.add_argument("--models", nargs="+", default=MODELS)
    args = ap.parse_args(argv)
    prefix = config.use(args.dataset)["prefix"]     # inputs and outputs in this dataset's folders

    found, curves, summary, keys = [], [], [], None
    exp = EXPECTED_ROWS.get(args.dataset)
    for m in args.models:
        path = config.PREDS_DIR / f"{prefix}_{m}_val.parquet"
        if not path.exists():
            print(f"skip {m}: {path.name} not found")
            continue
        y, yhat, keys = load(path)
        note = f" (WARNING: expected {exp:,})" if exp and len(y) != exp else ""
        print(f"found {path.name}: {len(y):,} headline rows{note}")
        found.append(m)
        c = scan(y, yhat).assign(model=m)
        curves.append(c)
        summary += summarise(m, y, yhat, c)
    for m, (y, yhat, bkeys) in load_baselines(prefix).items():
        name = f"baseline {m}"
        note = f" (WARNING: expected {exp:,})" if exp and len(y) != exp else ""
        if keys is not None:                          # same rows as the models' headline rows?
            same = len(bkeys) == len(keys) and len(bkeys.merge(keys, on=["series_id", "date"])) == len(keys)
            note += "" if same else " (WARNING: not the same rows as the models' headline rows)"
        print(f"computed {name} (Team A's baselines.py): {len(y):,} rows{note}")
        found.append(name)
        c = scan(y, yhat).assign(model=name)
        curves.append(c)
        summary += summarise(name, y, yhat, c)
    if not found:
        raise SystemExit("no preds files found; run train.py first")

    curves = pd.concat(curves, ignore_index=True)[["model", "ratio", "k", "nsc"]]
    summary = pd.DataFrame(summary)
    out = config.OUT_DIR
    summary.to_csv(out / f"{prefix}_stock_kscan.csv", index=False)
    curves.to_csv(out / f"{prefix}_stock_kscan_curves.csv", index=False)
    plot(curves, summary, out / f"{prefix}_stock_kscan.png", args.dataset)

    show = summary.assign(
        rel_improvement=(summary["rel_improvement"] * 100).map("{:.1f}%".format),
        edge=summary["edge"].map({True: "EDGE", False: ""}))
    print("\nBest stock multiplier k per model and cost ratio (val headline rows, q = k * yhat)")
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nwrote {prefix}_stock_kscan.csv, {prefix}_stock_kscan_curves.csv, {prefix}_stock_kscan.png to {out}")


if __name__ == "__main__":
    main()
