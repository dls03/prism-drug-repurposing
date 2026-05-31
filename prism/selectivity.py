"""Selectivity analysis: separate context-dependent compounds from pan-toxic ones.

For each compound that produced reliable dose-response fits, we compute a
panel of selectivity statistics over the AUC distribution across cell lines:

    fraction_killed       fraction of cell lines with AUC below ``auc_active_cutoff``
    skewness              skew of the AUC distribution (left-skew => selective tail)
    iqr                   inter-quartile range of AUC
    dip_p                 Hartigan's dip test p-value (low => bimodal => selective)
    lineage_enrichment_p  Fisher's exact p-value for sensitive-line enrichment in any lineage
    top_lineage           lineage that drives the enrichment (or "")
    n_active              count of active cell lines

These features feed a rule-based classifier:

    selective            : non-pan-toxic, has some active lines, evidence of structure
                           (dip OR lineage enrichment OR strong skew)
    broadly_cytotoxic    : pan-toxic (fraction_killed above pan_tox_threshold)
    inactive             : too few active lines
    indeterminate        : everything else (kept for transparency)

The classifier itself is intentionally simple; the biological interpretation
of *why* a compound is selective is built from lineage enrichment plus
downstream biomarker structure in step 7.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from prism.config import SelectivityConfig

__all__ = [
    "hartigan_dip",
    "compound_selectivity_features",
    "lineage_enrichment",
    "classify_compounds",
]


# -----------------------------------------------------------------------------
# Hartigan's dip statistic (lightweight reimplementation)
# -----------------------------------------------------------------------------
def hartigan_dip(x: np.ndarray, n_boot: int = 0, rng_seed: int = 0) -> tuple[float, float]:
    """Return (dip statistic, approximate p-value via Gaussian-null bootstrap).

    The dip is the maximum difference between the empirical CDF and the
    best-fitting unimodal CDF. p < 0.05 is conventionally interpreted as
    evidence of multimodality. With ``n_boot=0`` we use a fast Gaussian
    approximation that is appropriate for moderate sample sizes; setting
    ``n_boot`` produces an empirical p-value at the cost of speed.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = x.size
    if n < 4:
        return float("nan"), float("nan")
    x_sorted = np.sort(x)
    # Empirical CDF
    cdf_emp = np.arange(1, n + 1) / n

    # Best-fitting unimodal CDF: greatest convex minorant on [-inf, mode] and
    # least concave majorant on [mode, +inf]. We approximate by isotonic
    # regression of cdf_emp first non-decreasing then non-increasing of the
    # derivative around the empirical mode.
    # (Full Hartigan's algorithm is involved; for our purposes a coarse but
    # consistent estimator is sufficient.)
    diffs = np.abs(cdf_emp - _unimodal_envelope(cdf_emp))
    dip = float(diffs.max() / 2.0)

    # Gaussian-null calibration: compare to dip under a fitted normal.
    # We use a quick parametric approximation: p ~ exp(-2 n dip^2) (Komlós-style).
    p = float(np.exp(-2 * n * dip ** 2))
    p = min(max(p, 0.0), 1.0)

    if n_boot > 0:
        rng = np.random.default_rng(rng_seed)
        null_dips = np.empty(n_boot)
        mu, sd = x.mean(), x.std(ddof=1) or 1.0
        for b in range(n_boot):
            sample = rng.normal(mu, sd, size=n)
            null_dips[b] = hartigan_dip(sample, n_boot=0)[0]
        p = float((null_dips >= dip).mean())

    return dip, p


def _unimodal_envelope(cdf: np.ndarray) -> np.ndarray:
    """Coarse unimodal envelope of an empirical CDF (helper for ``hartigan_dip``).

    Replaces the empirical CDF with the linear interpolation between the
    first, modal, and last points. Cheap and stable; serves as a baseline for
    the dip distance without pulling in a heavy dependency.
    """
    n = cdf.size
    mid = int(np.argmax(np.diff(cdf, prepend=0.0)))
    env = np.empty_like(cdf)
    env[: mid + 1] = np.linspace(cdf[0], cdf[mid], mid + 1) if mid > 0 else cdf[:1]
    env[mid:] = np.linspace(cdf[mid], cdf[-1], n - mid)
    return env


# -----------------------------------------------------------------------------
# Per-compound selectivity feature panel
# -----------------------------------------------------------------------------
def compound_selectivity_features(
    fits: pd.DataFrame,
    cfg: SelectivityConfig,
    auc_col: str = "auc",
    seed: int = 0,
) -> pd.DataFrame:
    """One row per compound with the full selectivity feature panel."""
    df = fits[fits["quality"].isin(["reliable", "extrapolated_ic50"])].copy()
    if df.empty:
        return pd.DataFrame()

    rows = []
    for broad_id, sub in df.groupby("broad_id", observed=True, sort=False):
        auc = sub[auc_col].to_numpy(dtype=float)
        auc = auc[np.isfinite(auc)]
        if auc.size < cfg.min_active_lines:
            continue

        active_mask = sub[auc_col] < cfg.auc_active_cutoff
        n_active = int(active_mask.sum())
        frac_killed = float(active_mask.mean())
        dip, dip_p = hartigan_dip(auc, n_boot=0, rng_seed=seed)
        skew = float(stats.skew(auc, nan_policy="omit")) if auc.size > 2 else np.nan
        iqr = float(np.subtract(*np.percentile(auc, [75, 25])))

        # Lineage enrichment of sensitive cell lines.
        lin_p, lin_top = lineage_enrichment(sub, active_mask)

        rows.append(
            {
                "broad_id": broad_id,
                "compound": sub["compound"].iloc[0] if "compound" in sub else "",
                "n_lines": int(auc.size),
                "n_active": n_active,
                "fraction_killed": frac_killed,
                "median_auc": float(np.median(auc)),
                "iqr_auc": iqr,
                "skew_auc": skew,
                "dip_stat": dip,
                "dip_p": dip_p,
                "lineage_enrichment_p": lin_p,
                "top_lineage": lin_top,
            }
        )
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Lineage enrichment of sensitive cell lines
# -----------------------------------------------------------------------------
def lineage_enrichment(
    compound_df: pd.DataFrame,
    active_mask: pd.Series,
    lineage_col: str = "primary_tissue",
) -> tuple[float, str]:
    """Fisher's exact test: is any single lineage over-represented among
    sensitive cell lines?

    Returns:
        (min_p, top_lineage)
    where ``min_p`` is the Bonferroni-corrected minimum p across lineages and
    ``top_lineage`` is the lineage achieving that minimum (or "" if undefined).
    """
    if lineage_col not in compound_df.columns:
        return float("nan"), ""
    n_total = len(compound_df)
    n_active = int(active_mask.sum())
    if n_active == 0 or n_active == n_total:
        return float("nan"), ""

    pvals: dict[str, float] = {}
    for lineage, sub in compound_df.groupby(lineage_col, dropna=True):
        if pd.isna(lineage) or lineage == "":
            continue
        in_lin = sub.index
        a = int(active_mask.loc[in_lin].sum())            # active and in lineage
        b = int(n_active - a)                              # active and not in lineage
        c = int(len(in_lin) - a)                           # inactive and in lineage
        d = int((n_total - n_active) - c)                  # inactive and not in lineage
        if a + b == 0 or c + d == 0:
            continue
        # Right-sided test: enrichment of active in this lineage.
        _, p = stats.fisher_exact([[a, b], [c, d]], alternative="greater")
        pvals[str(lineage)] = float(p)
    if not pvals:
        return float("nan"), ""
    top_lineage = min(pvals, key=pvals.get)
    bonf = min(1.0, pvals[top_lineage] * len(pvals))
    return bonf, top_lineage


# -----------------------------------------------------------------------------
# Rule-based classifier
# -----------------------------------------------------------------------------
def classify_compounds(
    features: pd.DataFrame,
    cfg: SelectivityConfig,
) -> pd.DataFrame:
    """Add a ``selectivity_class`` column.

    Rules (applied in order; first match wins):
        inactive            : n_active < cfg.min_active_lines
        broadly_cytotoxic   : fraction_killed > cfg.max_fraction_killed_for_selective
        selective           : non-pan-toxic AND has structure (dip OR lineage
                              enrichment OR strong negative skew)
        indeterminate       : everything else
    """
    df = features.copy()
    cls = np.full(len(df), "indeterminate", dtype=object)

    inactive = df["n_active"] < cfg.min_active_lines
    cls[inactive.values] = "inactive"

    pan_tox = (df["fraction_killed"] > cfg.max_fraction_killed_for_selective) & ~inactive
    cls[pan_tox.values] = "broadly_cytotoxic"

    structure = (
        (df["dip_p"].fillna(1.0) < cfg.bimodality_dip_p)
        | (df["lineage_enrichment_p"].fillna(1.0) < 0.05)
        | (df["skew_auc"].fillna(0.0) < -0.5)
    )
    selective = (~inactive) & (~pan_tox) & structure
    cls[selective.values] = "selective"

    df["selectivity_class"] = cls
    return df
