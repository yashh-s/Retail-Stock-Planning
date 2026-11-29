"""Analysis A (ablation): how much does each feature group add?

Feature groups are added one at a time (cumulative), and each step is fitted with RF and XGBoost at the
benchmark winners' settings (read from <prefix>_results.csv; nothing is retuned) and scored on val:
    lags -> + rolling -> + memory -> + calendar -> + known-in-advance -> + static labels -> + aggregates (= all)
The last step is the benchmark's own feature set, so it must reproduce the logged val WAPE (printed as a check;
RF is exact, XGBoost on a GPU can differ in the 4th decimal).
One extra row per dataset tests an assumption from the column audit, on the full feature set:
    favorita_v1   all features minus onpromotion (is "planned promotions are known in advance" worth it?)
    m5_v1         sell_price + price_chg_4w replaced by price_lag_14, the price as of t - 14 (always allowed)
PCA vs no PCA is not refitted here: the benchmark already has it (pca_rf / pca_xgb and the ctrl_* controls),
and those rows are copied from <prefix>_results.csv into the output table.

Run from the repo root (after train.py has run for --models rf xgb on that dataset):
  python -m pipeline.analysis.ablation --dataset m5_v1          [--models rf xgb] [--n-jobs -1] [--quick]
  python -m pipeline.analysis.ablation --dataset favorita_v1
Rows: the same as train.py (train = split "train" & valid; val = split "val" & valid; headline = val rows with
lag_14). Test rows are never read.
Output (pipeline/datasets/<prefix>/results/; --quick adds "_quick" to every name and is not reportable):
  <prefix>_ablation_log.csv   one row per fit, written right after it (a crash loses nothing)
  <prefix>_ablation.csv       the table: step, model, features, WAPE, WAPE_all, NSC 3:1, MAE, delta vs the step before
  <prefix>_ablation.png       val WAPE per step for each model, baselines as dashed lines
"""
import argparse
import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pipeline import paths
from pipeline.benchmark_m5 import config, train
from pipeline.benchmark_m5.registry import build_rf, fit_xgb
from pipeline.data_prep import features as F, metrics     # Team A

LAGS = ["lag_14", "lag_21", "lag_28", "lag_35", "lag_364"]
ROLLING = ["roll_mean_14_28", "roll_std_14_28", "roll_mean_14_90"]
MEMORY = ["days_since_last_sale", "last_active_level"]
CALENDAR = ["dow", "month", "day_of_month"]
GROUPS = {   # dataset -> the dataset-specific groups (the shared ones above come first)
    "favorita_v1": {"known": ["onpromotion", "is_holiday"],
                    "static": ["store_nbr", "family", "type", "cluster", "city"],
                    "aggregates": ["store_lag_14", "cityfam_lag_14"]},
    "m5_v1": {"known": ["snap", "sell_price", "price_chg_4w",
                        "event_Cultural", "event_National", "event_Religious", "event_Sporting"],
              "static": ["store_id", "state_id", "item_id", "dept_id", "cat_id"],
              "aggregates": ["store_lag_14", "item_lag_14", "deptstore_lag_14"]},
}
ENCODING = {"rf": "codes", "xgb": "category"}           # the benchmark's encodings
QUICK_PARAMS = {"rf": {"max_features": 0.5, "min_samples_leaf": 10},      # only if a quick run has no results file
                "xgb": {"objective": "reg:squarederror", "max_depth": 8}}
COLORS = {"rf": "#54A24B", "xgb": "#4C78A8"}


def steps(dataset):
    """[(step name, feature list)], cumulative, plus the assumption check."""
    g = GROUPS[dataset]
    order = [("lags", LAGS), ("+ rolling", ROLLING), ("+ memory", MEMORY), ("+ calendar", CALENDAR),
             ("+ known in advance", g["known"]), ("+ static labels", g["static"]), ("+ aggregates (all)", g["aggregates"])]
    out, cols = [], []
    for name, group in order:
        cols = cols + group
        out.append((name, list(cols)))
    full = out[-1][1]
    if dataset == "m5_v1":
        out.append(("all, price as of t-14", [c for c in full if c not in ("sell_price", "price_chg_4w")] + ["price_lag_14"]))
    else:
        out.append(("all minus onpromotion", [c for c in full if c != "onpromotion"]))
    return out


def winner_params(prefix, sfx, dataset, models):
    path = config.OUT_DIR / f"{prefix}_results{sfx}.csv"
    params, logged = {}, {}
    res = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["dataset", "model"])
    res = res[res["dataset"] == dataset]
    for m in models:
        r = res[res["model"] == m]
        if len(r):
            params[m] = {k: v for k, v in json.loads(r.iloc[-1]["params"]).items() if k != "K"}
            logged[m] = float(r.iloc[-1]["WAPE"])
        elif sfx:
            params[m], logged[m] = QUICK_PARAMS[m], None
            print(f"note: no quick result for {m}; using {QUICK_PARAMS[m]}")
        else:
            raise SystemExit(f"{path.name} has no {m} row for {dataset}; run train.py --models {m} first")
    return params, logged, res


def fit_one(m, params, cols, tr, va, y_tr, y_va, head, n_jobs):
    Xtr = F.model_input(tr, features=cols, encoding=ENCODING[m])
    Xva = F.model_input(va, features=cols, encoding=ENCODING[m])
    t = time.time()
    if m == "rf":
        est = build_rf(params, n_jobs).fit(Xtr, y_tr)
        yhat, extra = est.predict(Xva), {"device": "cpu", "best_iter": None}
    else:
        est, yhat, extra = fit_xgb(params, Xtr, y_tr, Xva, y_va, head, n_jobs)
    fit_s = time.time() - t
    yhat = np.clip(yhat, 0, None)
    yh, ph = y_va[head], yhat[head]
    return {"WAPE": metrics.wape(yh, ph), "WAPE_all": metrics.wape(y_va, yhat), "NSC_3to1": metrics.nsc(yh, ph, 3, 1),
            "MAE": metrics.mae(yh, ph), "fit_s": round(fit_s, 1), "device": extra.get("device"),
            "best_iter": extra.get("best_iter"), "n_features": Xtr.shape[1]}


def append(path, row):
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def plot(table, base, path, dataset):
    main = table[table["kind"] == "cumulative"]
    names = list(dict.fromkeys(main["step"]))
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for m, d in main.groupby("model"):
        d = d.set_index("step").reindex(names)
        ax.plot(range(len(names)), d["WAPE"], marker="o", lw=2, color=COLORS.get(m), label=m)
    for i, (name, w) in enumerate(base.items()):
        ax.axhline(w, ls="--", lw=1, color="#888888")
        ax.text(len(names) - 0.6, w, f"baseline {name} {w:.3f}", va="bottom", ha="right", fontsize=8, color="#555555")
    ax.set_xticks(range(len(names)), names, rotation=20, ha="right")
    ax.set_ylabel("val WAPE (headline rows)")
    ax.set_title(f"{dataset}: val WAPE as feature groups are added (winner settings, no retuning)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(GROUPS))
    ap.add_argument("--models", nargs="+", default=["rf", "xgb"], choices=["rf", "xgb"])
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)
    cfg = config.use(args.dataset)
    prefix, sfx = cfg["prefix"], "_quick" if args.quick else ""
    if args.quick:
        print("*" * 70 + f"\n QUICK RUN: {train.QUICK_SERIES} series. Numbers are NOT reportable.\n" + "*" * 70)
    params, logged, res = winner_params(prefix, sfx, args.dataset, args.models)
    print("settings (benchmark winners):", params)

    df = train.load_table(args.dataset, None)                 # train + val rows only
    if args.dataset == "m5_v1":                               # price as of t - 14, within each series (consecutive days)
        df = df.sort_values(["series_id", "date"]).reset_index(drop=True)
        df["price_lag_14"] = df.groupby("series_id", observed=True)["sell_price"].shift(14)
    if args.quick:
        df = train.pick_series(df)
    feat = config.feature_columns(df.drop(columns=["price_lag_14"], errors="ignore"))
    plan = steps(args.dataset)
    if sorted(plan[-2][1]) != sorted(feat):
        raise SystemExit(f"the groups do not cover the table's features exactly: "
                         f"missing {sorted(set(feat) - set(plan[-2][1]))}, extra {sorted(set(plan[-2][1]) - set(feat))}")
    # keep the table's column order in every step: RF and XGBoost sample columns by position, so the full
    # step then reproduces the benchmark fit exactly (the price check puts price_lag_14 where sell_price was)
    pos = {c: i for i, c in enumerate(feat)}
    pos["price_lag_14"] = pos.get("sell_price", len(feat))
    plan = [(name, sorted(cols, key=pos.__getitem__)) for name, cols in plan]
    tr, va = config.rows(df, "train"), config.rows(df, "val")
    del df
    y_tr, y_va = tr["y"].to_numpy(float), va["y"].to_numpy(float)
    head = va["lag_14"].notna().to_numpy()
    print(f"train rows {len(tr):,} | val valid rows {len(va):,} | headline rows {int(head.sum()):,} | "
          f"{len(plan)} steps x {len(args.models)} models")

    log_path = config.OUT_DIR / f"{prefix}_ablation_log{sfx}.csv"
    run_id, rows, n, done = time.strftime("%Y%m%d_%H%M%S"), [], len(plan) * len(args.models), 0
    for i, (step, cols) in enumerate(plan):
        for m in args.models:
            r = fit_one(m, params[m], cols, tr, va, y_tr, y_va, head, args.n_jobs)
            row = {"run_id": run_id, "dataset": args.dataset, "step_no": i + 1, "step": step,
                   "kind": "cumulative" if i < len(plan) - 1 else "assumption check", "model": m,
                   "features": " ".join(cols), "params": json.dumps(params[m], sort_keys=True), **r, "quick": args.quick}
            append(log_path, row)
            rows.append(row)
            done += 1
            print(f"[{done}/{n}] {step:24s} {m:4s} {r['n_features']:3d} cols  WAPE {r['WAPE']:.4f}  "
                  f"NSC 3:1 {r['NSC_3to1']:.4f}  ({r['fit_s']:.0f}s, {r['device']})")

    table = pd.DataFrame(rows)
    main_rows = table[table["kind"] == "cumulative"].copy()
    main_rows["delta_WAPE"] = main_rows.groupby("model")["WAPE"].diff()
    full = main_rows.groupby("model").tail(1).set_index("model")["WAPE"]
    check = table[table["kind"] == "assumption check"].copy()
    check["delta_WAPE"] = check["WAPE"] - check["model"].map(full)       # vs all features
    for m in args.models:
        if logged.get(m) is not None:
            print(f"check: {m} with all features {full[m]:.5f} vs logged benchmark WAPE {logged[m]:.5f} "
                  f"(diff {full[m] - logged[m]:+.1e})")
    # PCA vs no PCA, from the benchmark (not refitted)
    pca = res[res["model"].isin(["rf", "ctrl_rf", "pca_rf", "xgb", "ctrl_xgb", "pca_xgb"])]
    pca = pca.assign(step="PCA (from benchmark): " + pca["model"], kind="pca from benchmark",
                     model=pca["model"].str.replace("ctrl_", "").str.replace("pca_", ""))[
        ["step", "kind", "model", "params", "WAPE", "WAPE_all", "NSC_3to1", "MAE", "K"]] if len(pca) else pd.DataFrame()
    out = pd.concat([main_rows, check, pca], ignore_index=True)
    keep = ["step", "kind", "model", "n_features", "WAPE", "delta_WAPE", "WAPE_all", "NSC_3to1", "MAE", "K",
            "fit_s", "device", "best_iter", "params", "features"]
    out = out.reindex(columns=keep)
    out.to_csv(config.OUT_DIR / f"{prefix}_ablation{sfx}.csv", index=False)

    base = {}
    scores = paths.results(prefix) / f"{prefix}_scores.csv"
    if scores.exists() and not args.quick:
        s = pd.read_csv(scores)
        base = s[s["split"] == "val"].set_index("model")["WAPE"].to_dict()
    plot(out, base, config.OUT_DIR / f"{prefix}_ablation{sfx}.png", args.dataset)
    print("\n" + out[["step", "model", "n_features", "WAPE", "delta_WAPE", "NSC_3to1"]].to_string(
        index=False, float_format=lambda v: f"{v:.4f}", na_rep="-"))
    print(f"\nwritten: {prefix}_ablation{sfx}.csv, {prefix}_ablation{sfx}.png, {log_path.name} in {config.OUT_DIR}")


if __name__ == "__main__":
    main()
