"""Biomarker association testing for selective compounds.

For each (compound, feature) pair we fit a linear model:

    sensitivity ~ feature + confounders

where sensitivity is the per-cell-line AUC, ``feature`` is one column of a
molecular-feature matrix (expression, copy number, mutation, methylation,
etc.), and ``confounders`` is at minimum the cell-line lineage (encoded
one-hot). The effect size is the regression coefficient on ``feature`` and
the significance is the per-coefficient p-value.

For speed at >10K features, the inner loop uses a closed-form OLS via
``numpy.linalg.lstsq`` on the residualised feature: regress out confounders
once per compound, then per-feature OLS on the residuals reduces to a
correlation. This is the standard "limma-style" partial correlation trick.

We adjust p-values via Benjamini-Hochberg over the per-compound feature axis.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from prism.config import BiomarkersConfig, PrismConfig
from prism.utils import resolve_path

__all__ = [
    "load_feature_matrix",
    "lineage_dummies",
    "residualize",
    "test_associations",
    "bh_fdr",
]


# -----------------------------------------------------------------------------
# Feature loading
# -----------------------------------------------------------------------------
def load_feature_matrix(
    cfg: PrismConfig,
    name: str,
    cell_lines: list[str] | None = None,
    min_variance: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load a feature matrix from ``features/`` (or top-level CCLE_*.csv).

    Returns ``(X, feature_meta)`` where:
        X            : DataFrame (cell line index, feature columns)
        feature_meta : DataFrame (feature, dtype, n_nonzero, variance)
    """
    raw = resolve_path(cfg.paths.raw, cfg.project_root)
    candidates = [
        raw / "features" / f"{name}.csv",
        raw / f"{name}.csv",
    ]
    src = next((p for p in candidates if p.exists()), None)
    if src is None:
        raise FileNotFoundError(f"No feature file found for {name!r} under {raw}")

    df = pd.read_csv(src, low_memory=False)
    # Many feature matrices are wide with the first column being the cell line id.
    first = df.columns[0]
    df = df.rename(columns={first: "depmap_id"}).set_index("depmap_id")

    if cell_lines is not None:
        df = df.reindex(cell_lines).dropna(how="all")

    # Drop fully-NaN columns and low-variance columns.
    df = df.loc[:, df.notna().any(axis=0)]
    if min_variance is not None and not df.empty:
        var = df.var(numeric_only=True)
        keep = var[var >= min_variance].index
        df = df[keep.tolist()]

    meta = pd.DataFrame(
        {
            "feature": df.columns,
            "n_nonzero": (df != 0).sum(axis=0).values,
            "variance": df.var(numeric_only=True).reindex(df.columns).values,
        }
    )
    return df, meta


# -----------------------------------------------------------------------------
# Confounder encoding
# -----------------------------------------------------------------------------
def lineage_dummies(lineage: pd.Series) -> pd.DataFrame:
    """One-hot encode a lineage column, dropping one column to avoid
    multicollinearity with the intercept."""
    dummies = pd.get_dummies(lineage.astype("string"), drop_first=True, dummy_na=False)
    dummies.columns = [f"lineage_{c}" for c in dummies.columns]
    return dummies.astype(float)


# -----------------------------------------------------------------------------
# Residualization (project out confounders)
# -----------------------------------------------------------------------------
def residualize(y: np.ndarray, X_conf: np.ndarray) -> np.ndarray:
    """Return y_resid = y - X_conf (X_conf'X_conf)^-1 X_conf' y.

    Linear projection of y onto the orthogonal complement of confounders.
    Subsequent per-feature correlation tests are mathematically equivalent
    to a full multivariate regression with all confounders.
    """
    if X_conf.size == 0:
        return y - y.mean()
    coef, *_ = np.linalg.lstsq(X_conf, y, rcond=None)
    return y - X_conf @ coef


# -----------------------------------------------------------------------------
# Per-feature association test (vectorised)
# -----------------------------------------------------------------------------
def test_associations(
    sensitivity: pd.Series,
    features: pd.DataFrame,
    confounders: pd.DataFrame | None = None,
    fdr_method: str = "bh",
    min_n: int = 10,
) -> pd.DataFrame:
    """Test every column of ``features`` for association with ``sensitivity``.

    All inputs are aligned to ``sensitivity.index``. NaN rows are dropped
    *jointly* between sensitivity and confounders before residualisation;
    per-feature NaNs are handled by per-column masking inside the loop.

    Returns a DataFrame indexed by feature with columns:
        feature, n, beta, se, t, p_value, q_value, r_partial
    """
    aligned = pd.concat([sensitivity.rename("y"), confounders if confounders is not None else None,
                         features], axis=1).dropna(subset=["y"])
    y = aligned["y"].to_numpy(dtype=float)

    conf_cols = list(confounders.columns) if confounders is not None else []
    # Drop confounder NaNs too.
    if conf_cols:
        keep = aligned[conf_cols].notna().all(axis=1)
        aligned = aligned.loc[keep]
        y = aligned["y"].to_numpy(dtype=float)
    X_conf = aligned[conf_cols].to_numpy(dtype=float) if conf_cols else np.empty((len(y), 0))

    if y.size < min_n:
        return pd.DataFrame(columns=["feature", "n", "beta", "se", "t", "p_value", "q_value", "r_partial"])

    # Add intercept to confounders so residualisation centres y.
    X_conf_aug = np.column_stack([np.ones(len(y)), X_conf]) if X_conf.size else np.ones((len(y), 1))
    y_resid = residualize(y, X_conf_aug)
    y_var = float(np.var(y_resid, ddof=1))
    if y_var == 0:
        return pd.DataFrame(columns=["feature", "n", "beta", "se", "t", "p_value", "q_value", "r_partial"])

    # Pre-extract feature matrix.
    F = aligned[features.columns].to_numpy(dtype=float)

    n_obs, n_feat = F.shape
    betas = np.full(n_feat, np.nan)
    ses = np.full(n_feat, np.nan)
    ts = np.full(n_feat, np.nan)
    ps = np.full(n_feat, np.nan)
    rs = np.full(n_feat, np.nan)
    ns = np.full(n_feat, 0, dtype=int)

    from scipy.stats import t as t_dist

    for j in range(n_feat):
        f = F[:, j]
        ok = np.isfinite(f) & np.isfinite(y_resid)
        nj = int(ok.sum())
        if nj < min_n:
            continue
        f_ok = f[ok]
        y_ok = y_resid[ok]
        f_resid = residualize(f_ok, X_conf_aug[ok])
        f_var = float(np.var(f_resid, ddof=1))
        if f_var == 0:
            continue
        cov = float(np.mean((f_resid - f_resid.mean()) * (y_ok - y_ok.mean())))
        beta = cov / f_var
        rss = float(np.sum((y_ok - beta * f_resid) ** 2))
        df_resid = nj - X_conf_aug.shape[1] - 1
        if df_resid <= 0:
            continue
        sigma2 = rss / df_resid
        se = float(np.sqrt(sigma2 / (f_var * (nj - 1))))
        t_stat = beta / se if se > 0 else np.nan
        p = 2 * t_dist.sf(abs(t_stat), df=df_resid) if np.isfinite(t_stat) else np.nan
        r_partial = float(np.corrcoef(f_resid, y_ok)[0, 1])
        betas[j], ses[j], ts[j], ps[j], rs[j], ns[j] = beta, se, t_stat, p, r_partial, nj

    out = pd.DataFrame(
        {
            "feature": features.columns,
            "n": ns,
            "beta": betas,
            "se": ses,
            "t": ts,
            "p_value": ps,
            "r_partial": rs,
        }
    )
    out["q_value"] = bh_fdr(out["p_value"]) if fdr_method == "bh" else out["p_value"]
    return out


def bh_fdr(p: pd.Series) -> pd.Series:
    """Benjamini-Hochberg FDR; preserves NaNs."""
    p = pd.Series(p).astype(float)
    out = p.copy()
    mask = p.notna()
    if not mask.any():
        return out
    _, q, _, _ = multipletests(p[mask].values, method="fdr_bh")
    out.loc[mask] = q
    return out
