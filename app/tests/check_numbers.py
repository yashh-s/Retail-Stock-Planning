"""Number checks for the Stock Planner app (no Streamlit UI).

For each dataset (favorita, m5):
  (i)   live predict_xgb on 200 random features_test rows equals policy_test_preds yhat (|diff| <= 1e-4)
  (ii)  planner maths on all in_baseline rows, with k from k_table, equals test_scores.csv xgb method B NSC
        for every cost ratio (|diff| <= 1e-6)
  (iii) explain_row: base + sum(contribs) equals the raw (unclipped) prediction on 20 rows
        (max |diff| <= 1e-5 * max(1, max |raw|))

Run from the repository root:  python -m app.tests.check_numbers
Exit code is 0 only if every check passes.
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

from app.core.model import explain_row, predict_xgb, prepare_matrix
from app.core.stocking import interpolate_k, parse_ratio, stocking_summary

DATASETS = ["favorita", "m5"]
SEED = 12345
TOL_PREDICT = 1e-4
TOL_NSC = 1e-6
TOL_EXPLAIN_REL = 1e-5  # relative to max(1, max |raw|)


def _read(ds: str):
    d = ROOT / "final_models" / ds
    preds = pd.read_parquet(d / "policy_test_preds.parquet")
    preds["series_id"] = preds["series_id"].astype(str)
    feats = pd.read_parquet(d / "features_test.parquet")
    feats["series_id"] = feats["series_id"].astype(str)
    scores = pd.read_csv(d / "test_scores.csv")
    k_table = pd.read_csv(d / "k_table.csv")
    bundle = joblib.load(d / "xgb.joblib")
    return preds, feats, scores, k_table, bundle


def check_predict(preds, feats, bundle) -> tuple[bool, str]:
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(len(feats), size=200, replace=False))
    rows = feats.iloc[idx].reset_index(drop=True)
    live = predict_xgb(bundle, rows)
    ref = rows[["series_id", "date"]].merge(preds[["series_id", "date", "yhat"]], on=["series_id", "date"], how="left")
    if ref["yhat"].isna().any():
        return False, f"{int(ref['yhat'].isna().sum())} sampled rows have no match in policy_test_preds"
    diff = np.abs(live.astype(float) - ref["yhat"].to_numpy(float))
    ok = bool(diff.max() <= TOL_PREDICT)
    return ok, f"max |live - saved yhat| = {diff.max():.2e} over {len(rows)} rows (tol {TOL_PREDICT:g})"


def check_planner(preds, scores, k_table) -> tuple[bool, str]:
    head = preds[preds["in_baseline"]]
    y = head["y"].to_numpy(float)
    yhat = head["yhat"].to_numpy(float)
    ref = scores[(scores["model"] == "xgb") & (scores["method"] == "B")]
    if ref.empty:
        return False, "no xgb method B rows in test_scores.csv"
    worst, lines, ok = 0.0, [], True
    for ratio in ref["ratio"]:
        c_u, c_o = parse_ratio(ratio)
        k, _, _ = interpolate_k(k_table, c_u, c_o, model="xgb")
        got = stocking_summary(y, yhat, k * yhat, c_u, c_o)["nsc"]
        want = float(ref.loc[ref["ratio"] == ratio, "NSC"].iloc[0])
        d = abs(got - want)
        worst = max(worst, d)
        if d > TOL_NSC:
            ok = False
            lines.append(f"{ratio}: app {got:.8f} vs test_scores {want:.8f} (k = {k:.2f})")
    msg = f"{len(ref)} ratios, {len(head):,} in_baseline rows, max |diff| = {worst:.2e} (tol {TOL_NSC:g})"
    if lines:
        msg += "; mismatches: " + "; ".join(lines)
    return ok, msg


def check_explain(feats, bundle) -> tuple[bool, str]:
    rng = np.random.default_rng(SEED + 1)
    idx = np.sort(rng.choice(len(feats), size=20, replace=False))
    est = bundle["estimator"]
    worst, raws = 0.0, []
    for i in idx:
        row = feats.iloc[[i]]
        base, contribs, _, _ = explain_row(bundle, row)
        Xe = prepare_matrix(bundle, row)
        kw = {"iteration_range": (0, int(bundle["best_iter"]))} if bundle.get("best_iter") else {}
        raw = float(est.predict(Xe, **kw)[0])  # unclipped prediction
        raws.append(abs(raw))
        worst = max(worst, abs((base + float(contribs.sum())) - raw))
    scale = max(1.0, max(raws))
    rel = worst / scale
    return rel <= TOL_EXPLAIN_REL, (
        f"max abs error = {worst:.2e}, relative error = {rel:.2e} (scale max(1, max|raw|) = {scale:.2f}, "
        f"tol {TOL_EXPLAIN_REL:g}) over 20 rows"
    )


def main() -> int:
    n_fail = 0
    for ds in DATASETS:
        print(f"\n=== {ds} ===")
        try:
            preds, feats, scores, k_table, bundle = _read(ds)
        except Exception as exc:  # missing files etc.
            print(f"FAIL  load files: {exc}")
            n_fail += 3
            continue
        checks = [
            ("(i) live predict_xgb == policy_test_preds yhat", lambda: check_predict(preds, feats, bundle)),
            ("(ii) planner NSC == test_scores xgb method B", lambda: check_planner(preds, scores, k_table)),
            ("(iii) explain_row base + contribs == raw prediction", lambda: check_explain(feats, bundle)),
        ]
        for name, fn in checks:
            try:
                ok, msg = fn()
            except Exception as exc:
                ok, msg = False, f"exception: {exc!r}\n{traceback.format_exc()}"
            print(f"{'PASS' if ok else 'FAIL'}  {name}: {msg}")
            n_fail += 0 if ok else 1
    print(f"\n{'ALL CHECKS PASSED' if n_fail == 0 else f'{n_fail} CHECK(S) FAILED'}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
