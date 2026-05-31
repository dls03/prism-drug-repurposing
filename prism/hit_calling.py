"""Hit calling for the primary screen.

A "hit" is a (compound, cell line) pair that shows meaningful growth inhibition
at the screening dose. We use two orthogonal gates that must both pass:

    1. **Viability threshold**: viability <= ``hit_calling.viability_threshold``
       (default 0.7 -- 30 percent growth inhibition).
    2. **Robust z-score**: per-compound, the cell line's viability is
       <= ``robust_z_threshold`` MADs below the compound median.

The two are intentionally redundant. A compound that kills everything will
fail (2) on most lines despite passing (1); a single noisy line will fail (1)
but not (2). Both together identify a cell line that is unusually sensitive
to a compound that has at least some activity.

We also compute compound-level reproducibility, which step 3 (hit triage)
uses to decide which compounds advance to dose-response.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from prism.config import HitCallingConfig

__all__ = [
    "robust_zscore_per_compound",
    "call_hits",
    "compound_reproducibility",
    "compound_summary",
]


# -----------------------------------------------------------------------------
# Robust z-score per compound
# -----------------------------------------------------------------------------
def robust_zscore_per_compound(
    collapsed_df: pd.DataFrame,
    value_col: str = "viability",
) -> pd.Series:
    """Median- and MAD-based z within each compound across cell lines.

    A negative value indicates a cell line that is more sensitive than the
    typical line for that compound.
    """
    out = pd.Series(np.nan, index=collapsed_df.index, dtype=float)
    for _, sub in collapsed_df.groupby("broad_id", observed=True, sort=False):
        v = sub[value_col].to_numpy(dtype=float)
        if not np.isfinite(v).any():
            continue
        med = np.nanmedian(v)
        mad = stats.median_abs_deviation(v[np.isfinite(v)], scale=1.0)
        if mad == 0:
            continue
        out.loc[sub.index] = (sub[value_col].values - med) / (1.4826 * mad)
    return out


# -----------------------------------------------------------------------------
# Hit calling (both gates applied)
# -----------------------------------------------------------------------------
def call_hits(
    collapsed_df: pd.DataFrame,
    cfg: HitCallingConfig,
    value_col: str = "viability",
) -> pd.DataFrame:
    """Return the collapsed table plus boolean ``is_hit`` and supporting columns.

    Adds:
        robust_z       : robust z-score per compound
        below_viability: True if value_col <= viability_threshold
        below_robust_z : True if robust_z <= robust_z_threshold
        is_hit         : both gates pass
    """
    df = collapsed_df.copy()
    df["robust_z"] = robust_zscore_per_compound(df, value_col=value_col)
    df["below_viability"] = df[value_col] <= cfg.viability_threshold
    df["below_robust_z"] = df["robust_z"] <= cfg.robust_z_threshold
    df["is_hit"] = df["below_viability"] & df["below_robust_z"]
    return df


# -----------------------------------------------------------------------------
# Reproducibility: replicate concordance per (compound, cell line)
# -----------------------------------------------------------------------------
def compound_reproducibility(
    long_df: pd.DataFrame,
    value_col: str = "viability",
) -> pd.DataFrame:
    """Per-compound, per-cell-line replicate concordance metrics.

    Operates on the *pre-collapse* long table because we need the individual
    replicate values. Returns columns:
        broad_id, depmap_id, n_replicates, replicate_cv, replicate_std,
        replicate_min, replicate_max.
    """
    df = long_df[long_df["perturbation_type"].eq("trt_cp")].copy()
    if value_col not in df.columns:
        raise ValueError(f"Column {value_col!r} not present; run normalization first.")

    out = (
        df.groupby(["broad_id", "depmap_id"], observed=True, dropna=False)[value_col]
        .agg(
            n_replicates="count",
            replicate_std="std",
            replicate_min="min",
            replicate_max="max",
            replicate_median="median",
        )
        .reset_index()
    )
    out["replicate_cv"] = out["replicate_std"] / out["replicate_median"].abs().replace(0.0, np.nan)
    return out


# -----------------------------------------------------------------------------
# Compound-level summary used by step 3 (triage)
# -----------------------------------------------------------------------------
def compound_summary(hits_df: pd.DataFrame, value_col: str = "viability") -> pd.DataFrame:
    """Aggregate hit information per compound for triage.

    Columns returned:
        broad_id, compound, moa, target,
        n_lines, n_hits, hit_rate,
        median_viability, min_viability, q05_viability,
        median_robust_z, fraction_below_0_5,
        selectivity_index (== n_hits / n_lines).
    """
    grp = hits_df.groupby(["broad_id"], observed=True, sort=False)

    def _q05(x):
        return float(np.nanpercentile(x, 5)) if x.notna().any() else np.nan

    out = grp.agg(
        compound=("compound", "first"),
        moa=("moa", "first") if "moa" in hits_df.columns else ("broad_id", "first"),
        target=("target", "first") if "target" in hits_df.columns else ("broad_id", "first"),
        n_lines=(value_col, "count"),
        n_hits=("is_hit", "sum"),
        median_viability=(value_col, "median"),
        min_viability=(value_col, "min"),
        q05_viability=(value_col, _q05),
        median_robust_z=("robust_z", "median"),
        fraction_below_0_5=(value_col, lambda x: float((x <= 0.5).mean())),
    ).reset_index()
    out["hit_rate"] = out["n_hits"] / out["n_lines"].replace(0, np.nan)
    out["selectivity_index"] = out["hit_rate"]
    return out
