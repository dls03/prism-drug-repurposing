"""Quality control metrics and filtering for plate-based screens.

Three levels of QC:

1. **Plate / cell-line level** -- separation between DMSO (vehicle) and positive
   controls per (plate, cell line). The two canonical metrics are:
       Z'-factor       (Zhang 1999): robust separation index in [-inf, 1]
       SSMD            (Zhang 2007): strictly standardized mean difference
   We also report dynamic range (log2 ratio of DMSO median to positive control
   median) and the number of DMSO wells available.

2. **Well-level outliers** -- on log2(MFI) within each (plate, cell line), wells
   that fall further than ``mad_outlier_k`` MADs from the per-group median are
   flagged. This catches pipetting errors and detection artifacts.

3. **Batch / pool effects** -- low-dimensional decomposition (PCA) of DMSO
   wells across pools gives a diagnostic of how much variance is captured by
   ``pool_id`` after normalization. The result feeds into the decision on
   whether ComBat is needed in notebook 04.

All public functions return tidy DataFrames so notebooks can display them and
the visualization module can plot them without further reshaping.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

from prism.config import PrismConfig, QCScreenConfig

__all__ = [
    "zprime",
    "ssmd",
    "compute_plate_metrics",
    "flag_well_outliers",
    "apply_qc_filters",
    "batch_pca",
]


# -----------------------------------------------------------------------------
# Pointwise statistics
# -----------------------------------------------------------------------------
def zprime(pos: np.ndarray, neg: np.ndarray) -> float:
    """Z'-factor (Zhang, 1999) using robust MAD-based spread.

    Z' = 1 - 3 * (sigma_pos + sigma_neg) / |mu_pos - mu_neg|

    We use median and 1.4826 * MAD as robust estimators because plate
    distributions are routinely contaminated by pipetting errors. A Z' above
    0.5 is excellent, above 0 is acceptable, below 0 means controls overlap.
    """
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if pos.size < 2 or neg.size < 2:
        return np.nan
    mu_p, mu_n = np.median(pos), np.median(neg)
    sd_p = 1.4826 * stats.median_abs_deviation(pos, scale=1.0)
    sd_n = 1.4826 * stats.median_abs_deviation(neg, scale=1.0)
    denom = abs(mu_p - mu_n)
    if denom == 0:
        return np.nan
    return 1.0 - 3.0 * (sd_p + sd_n) / denom


def ssmd(pos: np.ndarray, neg: np.ndarray) -> float:
    """Strictly Standardized Mean Difference (SSMD).

    SSMD = (mu_neg - mu_pos) / sqrt(sigma_neg^2 + sigma_pos^2)

    We compute with robust median + MAD, sign convention chosen so that
    a positive SSMD indicates negative controls (DMSO) sit above positive
    controls in MFI (i.e. the screen is working).
    """
    pos = np.asarray(pos, dtype=float)
    neg = np.asarray(neg, dtype=float)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if pos.size < 2 or neg.size < 2:
        return np.nan
    mu_p, mu_n = np.median(pos), np.median(neg)
    var_p = (1.4826 * stats.median_abs_deviation(pos, scale=1.0)) ** 2
    var_n = (1.4826 * stats.median_abs_deviation(neg, scale=1.0)) ** 2
    denom = np.sqrt(var_p + var_n)
    if denom == 0:
        return np.nan
    return (mu_n - mu_p) / denom


# -----------------------------------------------------------------------------
# Per-plate, per-cell-line metrics
# -----------------------------------------------------------------------------
def compute_plate_metrics(long_df: pd.DataFrame) -> pd.DataFrame:
    """Compute QC metrics per (plate, depmap_id) cell.

    The function operates on log2(MFI + 1) so that magnitudes are comparable
    across plates with different fluorescence baselines.

    Returns a tidy DataFrame with columns:
        plate, depmap_id, ccle_name, pool_id,
        n_dmso, n_pos, dmso_median_log2, pos_median_log2,
        dynamic_range_log2, zprime, ssmd, dmso_cv
    """
    df = long_df.copy()
    df["log2_mfi"] = np.log2(df["mfi"].clip(lower=0) + 1.0)

    rows = []
    for (plate, depmap_id), group in df.groupby(["plate", "depmap_id"], observed=True):
        dmso = group.loc[group["perturbation_type"].eq("vehicle_control"), "log2_mfi"].to_numpy()
        pos = group.loc[group["perturbation_type"].eq("positive_control"), "log2_mfi"].to_numpy()
        dmso = dmso[np.isfinite(dmso)]
        pos = pos[np.isfinite(pos)]
        rows.append(
            {
                "plate": plate,
                "depmap_id": depmap_id,
                "ccle_name": group["ccle_name"].iloc[0] if len(group) else pd.NA,
                "pool_id": group["pool_id"].iloc[0] if len(group) else pd.NA,
                "n_dmso": int(dmso.size),
                "n_pos": int(pos.size),
                "dmso_median_log2": float(np.median(dmso)) if dmso.size else np.nan,
                "pos_median_log2": float(np.median(pos)) if pos.size else np.nan,
                "dynamic_range_log2": (
                    float(np.median(dmso) - np.median(pos))
                    if dmso.size and pos.size
                    else np.nan
                ),
                "zprime": zprime(pos, dmso),
                "ssmd": ssmd(pos, dmso),
                "dmso_cv": (
                    float(np.std(dmso, ddof=1) / np.mean(dmso))
                    if dmso.size > 1 and np.mean(dmso) != 0
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Well-level outliers
# -----------------------------------------------------------------------------
def flag_well_outliers(
    long_df: pd.DataFrame,
    k_mad: float,
    group_keys: list[str] | None = None,
) -> pd.Series:
    """Boolean Series, aligned to ``long_df.index``, marking outlier wells.

    Operates on log2(MFI + 1). A well is an outlier within its
    (plate, depmap_id, perturbation_type) group if
        |log2_mfi - median| / (1.4826 * MAD) > k_mad
    """
    if group_keys is None:
        group_keys = ["plate", "depmap_id", "perturbation_type"]

    log2_mfi = np.log2(long_df["mfi"].clip(lower=0) + 1.0)
    medians = log2_mfi.groupby([long_df[k] for k in group_keys], observed=True).transform("median")
    mads = log2_mfi.groupby([long_df[k] for k in group_keys], observed=True).transform(
        lambda x: stats.median_abs_deviation(x, scale=1.0, nan_policy="omit")
    )
    scale = (1.4826 * mads).replace(0.0, np.nan)
    z = (log2_mfi - medians).abs() / scale
    return (z > k_mad).fillna(False)


# -----------------------------------------------------------------------------
# QC filter application
# -----------------------------------------------------------------------------
def apply_qc_filters(
    long_df: pd.DataFrame,
    qc_cfg: QCScreenConfig,
    metrics: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop wells/cells that fail QC. Returns (filtered_long_df, qc_report).

    Cell lines on a plate are removed if any of the following hold:
        * Z' below min_zprime
        * SSMD (when configured) below min_ssmd
        * dynamic_range_log2 below min_dynamic_range_log2 (when configured)
        * insufficient DMSO wells (n_dmso below min_dmso_wells_per_plate)
    Then well-level outliers above mad_outlier_k are dropped.

    The QC report mirrors the metrics frame plus columns:
        drop_reason : pipe-joined reasons
        dropped     : bool
    """
    metrics = metrics if metrics is not None else compute_plate_metrics(long_df)
    report = metrics.copy()

    reasons = [[] for _ in range(len(report))]
    if qc_cfg.min_zprime is not None:
        bad = report["zprime"] < qc_cfg.min_zprime
        for i in np.where(bad.fillna(True))[0]:
            reasons[i].append(f"zprime<{qc_cfg.min_zprime}")
    if qc_cfg.min_ssmd is not None:
        bad = report["ssmd"] < qc_cfg.min_ssmd
        for i in np.where(bad.fillna(True))[0]:
            reasons[i].append(f"ssmd<{qc_cfg.min_ssmd}")
    if qc_cfg.min_dynamic_range_log2 is not None:
        bad = report["dynamic_range_log2"] < qc_cfg.min_dynamic_range_log2
        for i in np.where(bad.fillna(True))[0]:
            reasons[i].append(f"dyn_range<{qc_cfg.min_dynamic_range_log2}")
    if qc_cfg.min_dmso_wells_per_plate is not None:
        bad = report["n_dmso"] < qc_cfg.min_dmso_wells_per_plate
        for i in np.where(bad)[0]:
            reasons[i].append(f"n_dmso<{qc_cfg.min_dmso_wells_per_plate}")

    report["drop_reason"] = ["|".join(r) for r in reasons]
    report["dropped"] = report["drop_reason"].ne("")

    # Build a mask over long_df rows.
    drop_pairs = set(map(tuple, report.loc[report["dropped"], ["plate", "depmap_id"]].values))
    key = list(zip(long_df["plate"], long_df["depmap_id"]))
    keep_mask = pd.Series([k not in drop_pairs for k in key], index=long_df.index)

    # Well-level outlier mask.
    outlier_mask = flag_well_outliers(long_df, k_mad=qc_cfg.mad_outlier_k)
    keep_mask &= ~outlier_mask

    filtered = long_df.loc[keep_mask].copy()
    return filtered, report


# -----------------------------------------------------------------------------
# Batch diagnostics
# -----------------------------------------------------------------------------
def batch_pca(
    long_df: pd.DataFrame,
    feature: Literal["dmso_only", "all_wells"] = "dmso_only",
    n_components: int = 5,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Run PCA across cell lines using mean log2(MFI) per pool/plate as the
    feature set. Used to visualize residual batch structure after correction.

    Returns:
        scores    : DataFrame (depmap_id index, PC columns, plus pool_id / lineage)
        explained : explained-variance ratio per component
    """
    from sklearn.decomposition import PCA

    df = long_df.copy()
    if feature == "dmso_only":
        df = df[df["perturbation_type"].eq("vehicle_control")]
    df["log2_mfi"] = np.log2(df["mfi"].clip(lower=0) + 1.0)

    # Per (depmap_id, plate) mean log2 MFI used as features.
    wide = df.pivot_table(
        index="depmap_id", columns="plate", values="log2_mfi", aggfunc="mean"
    )
    wide = wide.dropna(axis=1, how="all").fillna(wide.mean()).fillna(0.0)
    if wide.shape[1] < 2:
        return pd.DataFrame(), np.array([])

    n_components = min(n_components, wide.shape[1], wide.shape[0])
    pca = PCA(n_components=n_components, random_state=0)
    pc = pca.fit_transform(wide.values)
    cols = [f"PC{i + 1}" for i in range(n_components)]
    scores = pd.DataFrame(pc, index=wide.index, columns=cols)

    # Attach pool / lineage annotations for downstream colouring.
    meta = (
        df[["depmap_id", "pool_id", "primary_tissue"]]
        .drop_duplicates("depmap_id")
        .set_index("depmap_id")
    )
    scores = scores.join(meta, how="left").reset_index()
    return scores, pca.explained_variance_ratio_
