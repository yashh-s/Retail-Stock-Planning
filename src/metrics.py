"""Shared scoring functions. Everyone scores forecasts with these, so numbers are comparable.

WAPE  = sum|y - yhat| / sum y                                       primary forecast metric (on yhat)
NSC   = (c_u * sum max(y - q, 0) + c_o * sum max(q - y, 0)) / sum y  stocking cost (on q)
MAE   = mean |y - yhat|                                             typical miss, in units
RMSE  = sqrt(mean (y - yhat)^2)                                     punishes big misses more

NSC formula and costs are OUR ASSUMPTION: the problem statement names NSC but gives no formula.
Default c_u = 3 (a missed sale), c_o = 1 (a left-over unit). Change them here, in one place.
"""
import numpy as np
import pandas as pd

C_U = 3.0   # cost of one unit short   (lost sale)
C_O = 1.0   # cost of one unit too many (left over)


def wape(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return np.abs(y - yhat).sum() / y.sum()


def nsc(y, q, c_u=C_U, c_o=C_O):
    y, q = np.asarray(y, float), np.asarray(q, float)
    under = np.clip(y - q, 0, None).sum()      # units customers wanted but we didn't have
    over = np.clip(q - y, 0, None).sum()       # units left on the shelf
    return (c_u * under + c_o * over) / y.sum()


def mae(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return np.abs(y - yhat).mean()


def rmse(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return np.sqrt(((y - yhat) ** 2).mean())


def score(df, by=None, c_u=C_U, c_o=C_O):
    """All four metrics on a prediction table (columns y, yhat, optional q, valid).

    Only valid rows are scored (fake zeros are never graded). If q is missing, q = yhat.
    by: optional column(s) to score per group, e.g. "family" or ["store_nbr"].
    """
    if "valid" not in df.columns:
        raise ValueError("prediction table needs a 'valid' column, so fake zeros are not scored")
    d = df[df["valid"]]
    q = "q" if "q" in d.columns else "yhat"

    def _all(g):
        return pd.Series({"WAPE": wape(g["y"], g["yhat"]), "NSC": nsc(g["y"], g[q], c_u, c_o),
                          "MAE": mae(g["y"], g["yhat"]), "RMSE": rmse(g["y"], g["yhat"]),
                          "rows": len(g), "units": g["y"].sum()})

    if by is None:
        return _all(d)
    return d.groupby(by, observed=True).apply(_all, include_groups=False)


if __name__ == "__main__":
    # self-check on the toy example from the lessons
    y, yhat = [10, 0, 5], [8, 1, 5]
    print("toy 3 days : WAPE", round(wape(y, yhat), 3), " NSC", round(nsc(y, yhat), 3),
          " MAE", round(mae(y, yhat), 3), " RMSE", round(rmse(y, yhat), 3))
    y4, yhat4 = y + [50], yhat + [30]
    print("toy +day 4 : MAE", round(mae(y4, yhat4), 3), " RMSE", round(rmse(y4, yhat4), 3))
