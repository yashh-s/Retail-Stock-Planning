"""Scree plot for the PCA input block: how many components K to keep?

Run from the repo root:   python -m pipeline.benchmark_m5.pca_scree --dataset favorita_v1
Input:   pipeline/datasets/favorita/features/favorita_features_v1.parquet (TRAIN rows only; val and test rows are not read)
Output (pipeline/datasets/favorita/results/, prefix from config.py):
  <prefix>_pca_variance.csv   variant, component, explained_var_ratio, cumulative
  <prefix>_pca_loadings.csv   variant, component, one column per pca_col
  <prefix>_block_corr.csv     correlation of the pca_cols after log1p (pairwise, NaN skipped)
  <prefix>_block_corr.png     heatmap of that matrix
  <prefix>_pca_summary.json   row count, missing share, train medians, K at 80/90/95%, versions, run time
  <prefix>_pca_scree.png      explained variance per component, log1p vs raw
  <prefix>_pca_loadings.png   loadings heatmap of the log1p variant

Two variants are fitted: log1p (main) and raw (comparison). No GPU needed.
"""
import argparse
import json
import platform
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                       # no display needed
import matplotlib.pyplot as plt
import sklearn

from pipeline.benchmark_m5 import config
from pipeline.benchmark_m5.pca_block import make_block_pipeline

EXPECTED_TRAIN_ROWS = {"favorita_v1": 1_703_985, "m5_v1": 3_291_037}
VARIANTS = {"log1p": True, "raw": False}
THRESHOLDS = [0.80, 0.90, 0.95]

BAR, LINE, INK = "#4C78A8", "#E8833A", "#444444"      # colour-blind-safe blue / orange


def k_at(cum, thr):
    # Smallest K whose cumulative ratio reaches thr (tiny tolerance for float rounding)
    return int(np.argmax(cum >= thr - 1e-12)) + 1


def fit_variant(X, log1p):
    pipe = make_block_pipeline(n_components=None, log1p=log1p).fit(X)
    pca = pipe.named_steps["pca"]
    ratio = pca.explained_variance_ratio_
    return pipe, ratio, np.cumsum(ratio), pca.components_


def plot_scree(res, n, path, dataset):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    titles = {"log1p": "log1p, then standardise (main)", "raw": "raw values, standardised (comparison)"}
    for ax, (variant, r) in zip(axes, res.items()):
        x = np.arange(1, len(r["ratio"]) + 1)
        ax.bar(x, r["ratio"], color=BAR, width=0.7, label="explained ratio per component")
        ax.plot(x, r["cum"], color=LINE, marker="o", lw=2, label="cumulative")
        for thr in (0.90, 0.95):
            ax.axhline(thr, color=INK, ls="--", lw=1)
            ax.text(x[-1] + 0.45, thr, f"{thr:.2f}", va="bottom", ha="right", fontsize=8, color=INK)
        ax.set_xticks(x)
        ax.set_xlim(0.4, x[-1] + 0.6)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("principal component")
        ax.set_title(titles[variant], fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("share of variance explained")
    axes[0].legend(loc="center right", fontsize=8, frameon=False)
    fig.suptitle(f"PCA scree, {dataset} ({n:,} train rows)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_loadings(load, path, dataset):
    m = np.abs(load.to_numpy()).max()
    fig, ax = plt.subplots(figsize=(1.0 * load.shape[1] + 2, 0.55 * load.shape[0] + 2))
    im = ax.imshow(load.to_numpy(), cmap="RdBu_r", vmin=-m, vmax=m, aspect="auto")   # centred at 0
    ax.set_xticks(range(load.shape[1]), load.columns, rotation=45, ha="right")
    ax.set_yticks(range(load.shape[0]), load.index)
    for i in range(load.shape[0]):
        for j in range(load.shape[1]):
            v = load.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.6 * m else "black")
    ax.set_xlabel("input column (log1p, standardised)")
    ax.set_ylabel("principal component")
    ax.set_title(f"PCA loadings (log1p variant), {dataset}\nsign of a component is arbitrary", fontsize=10)
    fig.colorbar(im, ax=ax, label="loading")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_corr(corr, path, dataset):
    fig, ax = plt.subplots(figsize=(0.9 * corr.shape[1] + 2.5, 0.8 * corr.shape[0] + 1.5))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)      # centred at 0
    ax.set_xticks(range(corr.shape[1]), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(corr.shape[0]), corr.index)
    for i in range(corr.shape[0]):
        for j in range(corr.shape[1]):
            v = corr.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.6 else "black")
    ax.set_title(f"Correlation of the PCA block after log1p, {dataset} (train rows)", fontsize=10)
    fig.colorbar(im, ax=ax, label="Pearson correlation")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="favorita_v1")
    name = ap.parse_args().dataset
    cfg = config.use(name)                    # outputs go to this dataset's results/ folder
    pca_cols, prefix = cfg["pca_cols"], cfg["prefix"]
    if not pca_cols:
        raise SystemExit(f"{name} has no pca_cols in config.py; nothing to do")

    # Filter while reading: val and test rows are never loaded
    df = config.load(name, columns=["split", "valid"] + pca_cols, filters=[("split", "==", "train")])
    train = config.rows(df, "train")
    X = train[pca_cols]
    n = len(X)
    print(f"train rows (split == 'train' & valid): {n:,}")
    assert set(df["split"].astype(str).unique()) <= {"train"}, "a non-train row was loaded"
    print("no val/test row was read or used")
    exp = EXPECTED_TRAIN_ROWS.get(name)
    if exp is not None:
        print(f"expected {exp:,}: " + ("matches" if n == exp else f"WARNING, differs by {n - exp:+,}"))

    miss = X.isna().mean()
    medians = X.median()                     # the values SimpleImputer(median) fills with
    print("\nmissing share and train median per column:")
    print(pd.DataFrame({"missing_share": miss.round(4), "train_median": medians}).to_string())

    res = {}
    for variant, log1p in VARIANTS.items():
        pipe, ratio, cum, comps = fit_variant(X, log1p)
        res[variant] = {"ratio": ratio, "cum": cum, "comps": comps,
                        "K": {f"K_at_{int(t * 100)}": k_at(cum, t) for t in THRESHOLDS}}

    print("\ncomponent  ratio_log1p  cum_log1p   ratio_raw  cum_raw")
    for i in range(len(pca_cols)):
        a, b = res["log1p"], res["raw"]
        print(f"pc_{i + 1:<6} {a['ratio'][i]:11.4f} {a['cum'][i]:10.4f} {b['ratio'][i]:11.4f} {b['cum'][i]:8.4f}")
    for v, r in res.items():
        print(f"{v:6s} smallest K reaching 80/90/95%: {r['K']['K_at_80']} / {r['K']['K_at_90']} / {r['K']['K_at_95']}")

    out = config.OUT_DIR
    pcs = [f"pc_{i + 1}" for i in range(len(pca_cols))]
    pd.DataFrame([{"variant": v, "component": pcs[i], "explained_var_ratio": r["ratio"][i], "cumulative": r["cum"][i]}
                  for v, r in res.items() for i in range(len(pcs))]
                 ).to_csv(out / f"{prefix}_pca_variance.csv", index=False)
    pd.concat([pd.DataFrame(r["comps"], columns=pca_cols).assign(variant=v, component=pcs)
               [["variant", "component"] + pca_cols] for v, r in res.items()]
              ).to_csv(out / f"{prefix}_pca_loadings.csv", index=False)

    # Same train rows already in memory; pairwise-complete so missing lags do not drop whole rows
    corr = np.log1p(X).corr()
    corr.to_csv(out / f"{prefix}_block_corr.csv")
    plot_corr(corr, out / f"{prefix}_block_corr.png", name)

    plot_scree(res, n, out / f"{prefix}_pca_scree.png", name)
    plot_loadings(pd.DataFrame(res["log1p"]["comps"], index=pcs, columns=pca_cols),
                  out / f"{prefix}_pca_loadings.png", name)

    summary = {"dataset": name, "n_train_rows": n, "pca_cols": pca_cols,
               "missing_share": miss.to_dict(), "train_medians": medians.to_dict(),
               "K": {v: r["K"] for v, r in res.items()},
               "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                            "numpy": np.__version__, "scikit-learn": sklearn.__version__,
                            "matplotlib": matplotlib.__version__},
               "run_time_s": round(time.time() - t0, 1), "random_state": config.RANDOM_STATE}
    (out / f"{prefix}_pca_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote 7 files to {out}   ({summary['run_time_s']} s)")
