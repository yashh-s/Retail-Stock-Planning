"""PCA input block, reused by the pca_rf and pca_xgb models.

The continuous sales-level columns (lags, rolling stats, store/city aggregates) are highly
correlated. This block replaces them by K principal components; every other column passes
through unchanged.

Run (self-test on synthetic data), from the repo root:   python -m pipeline.benchmark_m5.pca_block
Input:   none (synthetic)
Output:  console only

Use in code:
    pca = PCAFeatures(pca_cols, n_components=K).fit(train_rows)   # TRAIN rows only
    X_val = pca.transform(val_rows)
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

RANDOM_STATE = 42


def _log1p_checked(Z):
    # Sales are never negative; a negative value here means a wrong column or a bad join
    if Z.size and Z.min() < 0:
        raise ValueError(f"PCA block has a negative value after imputation (min {Z.min():.4g}); "
                         "sales-level columns must be >= 0 before log1p")
    return np.log1p(Z)


def make_block_pipeline(n_components=None, log1p=True, rotate=True):
    """impute (train median) -> log1p -> standardise -> PCA (PCA step left out when rotate=False)."""
    # Series sizes differ by orders of magnitude; without a log, PC1 mostly measures series size
    log_step = FunctionTransformer(_log1p_checked) if log1p else "passthrough"
    steps = [
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),   # fill NaN with the TRAIN median
        ("log1p", log_step),
        ("scale", StandardScaler()),
    ]
    if rotate:
        steps.append(("pca", PCA(n_components=n_components, svd_solver="full", random_state=RANDOM_STATE)))
    return Pipeline(steps)


class PCAFeatures(BaseEstimator, TransformerMixin):
    """Replace pca_cols by pc_1..pc_K and add block_missing_count; keep all other columns.

    rotate=False is the control: same imputation, log1p and standardisation, but no PCA.
    The columns become z_<col> (standardised values; n_components is ignored). Comparing it with
    the PCA version separates the cost of imputation from the cost of rotation.
    """

    def __init__(self, pca_cols, n_components=None, log1p=True, rotate=True):
        self.pca_cols = pca_cols
        self.n_components = n_components
        self.log1p = log1p
        self.rotate = rotate

    def fit(self, X, y=None):
        # The caller passes TRAIN rows only, so medians, scaling and components never see val/test
        self.pipe_ = make_block_pipeline(self.n_components, self.log1p, self.rotate)
        self.pipe_.fit(X[list(self.pca_cols)])
        if not self.rotate:
            self.pc_names_ = [f"z_{c}" for c in self.pca_cols]
            self.explained_variance_ratio_ = self.loadings_ = None
            return self
        pca = self.pipe_.named_steps["pca"]
        self.pc_names_ = [f"pc_{i + 1}" for i in range(pca.n_components_)]
        self.explained_variance_ratio_ = pca.explained_variance_ratio_
        self.loadings_ = pd.DataFrame(pca.components_, index=self.pc_names_,
                                      columns=list(self.pca_cols))
        return self

    def transform(self, X):
        cols = list(self.pca_cols)
        block = X[cols]
        pcs = pd.DataFrame(self.pipe_.transform(block).astype("float32"),
                           index=X.index, columns=self.pc_names_)
        # Imputing hides "this lag was missing"; keep that information as a count
        pcs["block_missing_count"] = block.isna().sum(axis=1).astype("int16")
        return pd.concat([X.drop(columns=cols), pcs], axis=1)


if __name__ == "__main__":
    rng = np.random.default_rng(RANDOM_STATE)
    n, cols = 5000, ["a", "b", "c", "d", "e"]
    size = np.exp(rng.normal(2, 1.5, n))                      # series size spans orders of magnitude
    block = pd.DataFrame({c: size * rng.uniform(0.5, 1.5, n) for c in cols})
    block = block.mask(rng.random(block.shape) < 0.1)         # ~10% missing
    X = pd.concat([block, pd.DataFrame({
        "dow": rng.integers(0, 7, n).astype("int8"),
        "store": pd.Categorical(rng.choice(["s1", "s2", "s3"], n)),
        "other": rng.normal(size=n).astype("float32")})], axis=1)
    X.index = rng.permutation(n) + 100                        # non-default index must survive
    train, new = X.iloc[:4000], X.iloc[4000:]
    train_before = train.copy()

    for log1p in [True, False]:
        f = PCAFeatures(cols, n_components=None, log1p=log1p).fit(train)
        out = f.transform(new)
        K = len(cols)
        assert list(out.columns) == ["dow", "store", "other"] + [f"pc_{i}" for i in range(1, K + 1)] + ["block_missing_count"], out.columns
        assert all(out[f"pc_{i}"].dtype == np.float32 for i in range(1, K + 1))
        assert out["store"].dtype == X["store"].dtype and out["dow"].dtype == X["dow"].dtype
        assert out["other"].dtype == X["other"].dtype
        assert out.index.equals(new.index)
        assert (out["block_missing_count"] == new[cols].isna().sum(axis=1)).all()
        pd.testing.assert_frame_equal(train, train_before)    # input not modified

        # K = all components: PCA is a rotation, so pcs @ components_ gives back the standardised block
        pipe = f.pipe_
        Z = pipe[:-1].transform(new[cols])                    # impute -> log -> scale
        pcs = out[f.pc_names_].to_numpy(dtype="float64")
        recon = pcs @ pipe.named_steps["pca"].components_
        assert np.allclose(recon, Z, atol=1e-3), np.abs(recon - Z).max()
        assert abs(f.explained_variance_ratio_.sum() - 1) < 1e-9
        assert f.loadings_.shape == (K, K)

        # transform must not refit: fitted state is unchanged, and an all-missing row = the train-median row
        comps, med = pipe.named_steps["pca"].components_.copy(), pipe.named_steps["impute"].statistics_.copy()
        probe = pd.DataFrame([[np.nan] * K, list(med)], columns=cols, index=[1, 2])
        pr = f.transform(probe)
        assert np.allclose(pr.loc[1, f.pc_names_].to_numpy(float), pr.loc[2, f.pc_names_].to_numpy(float), atol=1e-5)
        assert pr.loc[1, "block_missing_count"] == K and pr.loc[2, "block_missing_count"] == 0
        assert np.array_equal(pipe.named_steps["pca"].components_, comps)
        assert np.array_equal(pipe.named_steps["impute"].statistics_, med)
        print(f"log1p={log1p}: OK  (cum. variance of PC1 = {f.explained_variance_ratio_[0]:.3f})")

    # Fewer components than inputs
    f3 = PCAFeatures(cols, n_components=3).fit(train)
    assert [c for c in f3.transform(new).columns if c.startswith("pc_")] == ["pc_1", "pc_2", "pc_3"]

    # A negative value must fail clearly
    bad = train.copy()
    bad.iloc[0, 0] = -1.0
    try:
        PCAFeatures(cols).fit(bad)
        raise AssertionError("negative value was not caught")
    except ValueError as e:
        print("negative check OK:", str(e)[:60], "...")
    # Control (rotate=False): z_<col> = standardised block, same missing count, nothing else changes
    fz = PCAFeatures(cols, rotate=False).fit(train)
    oz = fz.transform(new)
    assert list(oz.columns) == ["dow", "store", "other"] + [f"z_{c}" for c in cols] + ["block_missing_count"], oz.columns
    assert oz["store"].dtype == X["store"].dtype and oz.index.equals(new.index)
    Zc = fz.pipe_.transform(new[cols])
    assert np.allclose(oz[[f"z_{c}" for c in cols]].to_numpy(float), Zc, atol=1e-5)
    assert abs(Zc.mean()) < 0.5 and all(oz[f"z_{c}"].dtype == np.float32 for c in cols)
    assert (oz["block_missing_count"] == new[cols].isna().sum(axis=1)).all()
    assert "pca" not in fz.pipe_.named_steps
    print("rotate=False control OK")
    print("self-test passed")
