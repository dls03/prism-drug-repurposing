"""Normalization of raw MFI to viability, replicate collapse, and batch
correction.

Pipeline (canonical order):

    raw MFI                                       -- io.load_long(...)
    -> log2(MFI + pseudocount)                    -- log_transform
    -> DMSO fold-change per (plate, depmap_id)    -- dmso_fold_change
    -> (optional) spike-in normalization          -- spike_in_normalize
    -> (optional) ComBat batch correction         -- combat_correct
    -> collapse replicates                        -- collapse_replicates
    -> viability table: (compound, dose, cell)    -- final long output

Each step is a pure function on long-format DataFrames. Outputs add columns
rather than mutating ``mfi`` so the trace is auditable.

Columns added (cumulative):
    log2_mfi         : log2(MFI + pseudocount)
    log2_fc          : log2_mfi - per-(plate, cell line) DMSO median
    viability        : 2 ** log2_fc, clipped to [0, ~2]
    viability_norm   : viability after spike-in / ComBat correction (if applied)
"""

from __future__ import annotations

import logging
import warnings
from typing import Literal

import numpy as np
import pandas as pd

from prism.config import NormalizationConfig, PrismConfig

_logger = logging.getLogger("prism.normalization")

__all__ = [
    "log_transform",
    "dmso_fold_change",
    "spike_in_normalize",
    "combat_correct",
    "collapse_replicates",
    "normalize_primary",
    "normalize_secondary",
]


# -----------------------------------------------------------------------------
# Step 1: log transform
# -----------------------------------------------------------------------------
def log_transform(long_df: pd.DataFrame, pseudocount: float = 1.0) -> pd.DataFrame:
    """Add ``log2_mfi`` column. Idempotent: skips if already present."""
    out = long_df
    if "log2_mfi" not in out.columns:
        out = out.copy()
        out["log2_mfi"] = np.log2(out["mfi"].clip(lower=0).astype(float) + pseudocount)
    return out


# -----------------------------------------------------------------------------
# Step 2: DMSO fold-change normalization (per plate + cell line)
# -----------------------------------------------------------------------------
def dmso_fold_change(
    long_df: pd.DataFrame,
    group_keys: list[str] | None = None,
) -> pd.DataFrame:
    """Add ``log2_fc`` and ``viability``.

    Subtracts the per-group DMSO median (in log2 space) from every well in the
    group. This is equivalent to a per-(plate, cell line) DMSO fold-change.

    A small number of (plate, cell line) groups may have no DMSO wells after
    QC; those rows get NaN viability and are filtered downstream.
    """
    group_keys = group_keys or ["plate", "depmap_id"]
    df = log_transform(long_df)
    if "log2_fc" in df.columns and "viability" in df.columns:
        return df

    df = df.copy()
    dmso = df[df["perturbation_type"].eq("vehicle_control")]
    medians = (
        dmso.groupby(group_keys, observed=True)["log2_mfi"]
        .median()
        .rename("_dmso_log2_median")
        .reset_index()
    )
    df = df.merge(medians, on=group_keys, how="left")
    df["log2_fc"] = df["log2_mfi"] - df["_dmso_log2_median"]
    df["viability"] = np.power(2.0, df["log2_fc"]).clip(lower=0.0, upper=4.0)
    df = df.drop(columns="_dmso_log2_median")
    return df


# -----------------------------------------------------------------------------
# Step 3: Spike-in normalization (secondary only)
# -----------------------------------------------------------------------------
def spike_in_normalize(
    long_df: pd.DataFrame,
    spike_keyword: str = "spike",
    case_insensitive: bool = True,
) -> pd.DataFrame:
    """Adjust ``log2_mfi`` for per-well spike-in barcode signal.

    The secondary screen includes inert spike-in barcodes per well. Their
    median log2(MFI) per well represents PCR amplification + Luminex detection
    bias; we subtract this from every cell-line measurement in the same well.

    ``spike_keyword`` is the substring used to identify spike-in rows in the
    ``depmap_id`` column. Pass it from ``cfg.normalization.spike_in.identifier_keyword``
    so the convention is configurable rather than baked in.

    If no spike-in rows are found, we log an explicit WARNING and return the
    input unchanged so the caller (and report) can see the no-op.
    """
    df = log_transform(long_df)
    is_spike = (
        df["depmap_id"]
        .astype("string")
        .str.contains(spike_keyword, case=not case_insensitive, na=False, regex=False)
    )
    n_spike = int(is_spike.sum())
    if n_spike == 0:
        _logger.warning(
            "spike_in_normalize: no spike-in rows matched keyword=%r (case_insensitive=%s); "
            "skipping spike-in correction. Adjust normalization.spike_in.identifier_keyword "
            "if the bundle uses a different convention.",
            spike_keyword,
            case_insensitive,
        )
        return df
    _logger.info("spike_in_normalize: matched %d spike-in rows using keyword=%r", n_spike, spike_keyword)

    df = df.copy()
    spike_per_well = (
        df[is_spike]
        .groupby("column_id", observed=True)["log2_mfi"]
        .median()
        .rename("_spike_log2_median")
        .reset_index()
    )
    df = df.merge(spike_per_well, on="column_id", how="left")
    df["log2_mfi"] = df["log2_mfi"] - df["_spike_log2_median"].fillna(0.0)
    df = df.drop(columns="_spike_log2_median")
    # Recompute viability since log2_mfi changed.
    df = df.drop(columns=[c for c in ("log2_fc", "viability") if c in df.columns])
    df = dmso_fold_change(df)
    return df


# -----------------------------------------------------------------------------
# Step 4: ComBat batch correction (optional)
# -----------------------------------------------------------------------------
def combat_correct(
    long_df: pd.DataFrame,
    batch_key: str = "pool_id",
    bio_covariates: list[str] | None = None,
    parametric: bool = True,
) -> pd.DataFrame:
    """Apply ComBat-style batch correction on the ``viability`` column.

    Operates compound-wise on a (cell line x batch) matrix of viabilities at a
    fixed dose. For the primary screen there is one dose, so this is direct.
    For the secondary screen, callers should apply ComBat per-dose then
    recombine, or use the dose as a bio-covariate.

    Implementation notes:
      * Uses ``inmoose.pycombat`` if available; otherwise falls back to a
        simple location-scale adjustment per batch which preserves the bio
        covariate means.
      * NaN viabilities are passed through unchanged.

    The function adds ``viability_norm`` and leaves ``viability`` untouched.
    """
    bio_covariates = bio_covariates or []
    df = long_df.copy()

    if "viability" not in df.columns:
        raise ValueError("combat_correct requires viability column (run dmso_fold_change first).")

    df["viability_norm"] = df["viability"]

    if batch_key not in df.columns or df[batch_key].nunique(dropna=True) < 2:
        return df

    try:
        from inmoose.pycombat import pycombat  # type: ignore
        _logger.info("combat_correct: using inmoose.pycombat (parametric=%s)", parametric)
        use_pycombat = True
    except ImportError:
        _logger.warning(
            "combat_correct: inmoose.pycombat unavailable; falling back to a per-batch "
            "location-scale adjustment. Install `inmoose` for parametric ComBat. "
            "Report MUST surface this fallback so results are not silently model-dependent."
        )
        pycombat = None
        use_pycombat = False

    if not use_pycombat:
        # Vectorised location-scale fallback: mathematically equivalent to
        # applying ``_location_scale_adjust`` to each compound's (cell line x
        # batch) matrix, but computed with groupby-transforms on the long frame.
        # This is O(rows) and avoids ~1.5k per-compound pivots plus a 23.5M-row
        # concat/merge, which are intractable on the secondary screen under the
        # available memory.
        return _location_scale_correct_long(df, batch_key)

    # inmoose available: correct each compound's (cell line x batch) matrix and
    # collect the per-compound corrections. Each well (column_id) holds exactly
    # one compound, so the (depmap_id, column_id) keys are disjoint across
    # compounds; we project all corrections back with a SINGLE merge rather than
    # one merge per compound (which was O(compounds x rows) and timed out).
    corrections: list[pd.DataFrame] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for _compound, sub in df.groupby("broad_id", observed=True, sort=False):
            if sub["perturbation_type"].iloc[0] != "trt_cp":
                continue
            wide = sub.pivot_table(
                index="depmap_id", columns="column_id", values="viability", aggfunc="mean"
            ).dropna(how="all")
            if wide.shape[1] < 2:
                continue
            batches = (
                sub.drop_duplicates("column_id").set_index("column_id")[batch_key]
                .reindex(wide.columns)
            )
            if batches.nunique(dropna=True) < 2:
                continue
            mod = None
            if bio_covariates:
                mod = sub.drop_duplicates("column_id").set_index("column_id")[bio_covariates]
                mod = mod.reindex(wide.columns)
            try:
                corrected = pycombat(wide.values, batches.values,
                                     mod=mod.values if mod is not None else None,
                                     par_prior=parametric)
            except Exception:
                # Fall back to mean-centering per batch.
                corrected = _location_scale_adjust(wide.values, batches.values)
            wide_corr = pd.DataFrame(corrected, index=wide.index, columns=wide.columns)
            # Project back into long_df by (depmap_id, column_id).
            stacked = wide_corr.stack().rename("viability_norm").reset_index()
            stacked.columns = ["depmap_id", "column_id", "viability_norm"]
            corrections.append(stacked)

    if corrections:
        all_corr = pd.concat(corrections, ignore_index=True)
        df = df.merge(all_corr, on=["depmap_id", "column_id"], how="left", suffixes=("", "_new"))
        df["viability_norm"] = df["viability_norm_new"].combine_first(df["viability_norm"])
        df = df.drop(columns="viability_norm_new")

    return df


def _location_scale_correct_long(df: pd.DataFrame, batch_key: str) -> pd.DataFrame:
    """Vectorised equivalent of per-compound :func:`_location_scale_adjust`.

    For every treatment (``trt_cp``) measurement, align each
    (compound, cell line, batch) group to the (compound, cell line) grand
    distribution::

        viability_norm = (v - batch_mean) / batch_sd * grand_sd + grand_mean

    Standard deviations are population (ddof=0) to match ``np.nanstd``; a zero
    batch sd is treated as 1.0 (no rescale) and a zero grand sd leaves the
    spread unscaled, exactly as the matrix routine does. Controls and NaN
    viabilities are left unchanged. Everything is computed with four
    groupby-transforms, so it is linear in the number of rows and needs no
    pivot or merge. ``df`` is assumed to already carry ``viability_norm`` set
    to ``viability``; it is modified and returned.
    """
    trt = df["perturbation_type"] == "trt_cp"
    v = df["viability"].where(trt)  # NaN out controls so they do not affect stats

    work = df[["broad_id", "depmap_id", batch_key]].copy()
    work["v"] = v
    work["vsq"] = v * v

    g_keys = ["broad_id", "depmap_id"]
    b_keys = ["broad_id", "depmap_id", batch_key]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        gm = work.groupby(g_keys, observed=True)["v"].transform("mean")
        gmsq = work.groupby(g_keys, observed=True)["vsq"].transform("mean")
        bm = work.groupby(b_keys, observed=True)["v"].transform("mean")
        bmsq = work.groupby(b_keys, observed=True)["vsq"].transform("mean")

    grand_sd = np.sqrt((gmsq - gm * gm).clip(lower=0))
    batch_sd = np.sqrt((bmsq - bm * bm).clip(lower=0))
    batch_sd_safe = batch_sd.mask(batch_sd == 0, 1.0)
    grand_factor = grand_sd.mask(grand_sd == 0, 1.0)

    corrected = (work["v"] - bm) / batch_sd_safe * grand_factor + gm
    df["viability_norm"] = corrected.where(trt & corrected.notna(), df["viability"])
    return df


def _location_scale_adjust(mat: np.ndarray, batches: np.ndarray) -> np.ndarray:
    """Per-batch mean-and-scale alignment, preserving the grand mean per row."""
    out = mat.astype(float).copy()
    grand_means = np.nanmean(out, axis=1, keepdims=True)
    grand_sds = np.nanstd(out, axis=1, keepdims=True)
    for b in np.unique(batches):
        if pd.isna(b):
            continue
        mask = batches == b
        sub = out[:, mask]
        bm = np.nanmean(sub, axis=1, keepdims=True)
        bs = np.nanstd(sub, axis=1, keepdims=True)
        bs[bs == 0] = 1.0
        out[:, mask] = (sub - bm) / bs * np.where(grand_sds == 0, 1.0, grand_sds) + grand_means
    return out


# -----------------------------------------------------------------------------
# Step 5: Replicate collapse
# -----------------------------------------------------------------------------
def collapse_replicates(
    long_df: pd.DataFrame,
    method: Literal["median", "mean", "tukey"] = "median",
    value_col: str | None = None,
    group_keys: list[str] | None = None,
) -> pd.DataFrame:
    """Collapse technical replicates to a single value per
    (compound, dose, cell line). The replicate count is preserved as
    ``n_replicates`` and the per-replicate concordance as ``replicate_cv``.
    """
    value_col = value_col or ("viability_norm" if "viability_norm" in long_df.columns else "viability")
    group_keys = group_keys or ["screen", "broad_id", "compound", "dose_uM", "depmap_id"]

    df = long_df[long_df["perturbation_type"].eq("trt_cp")].copy()

    if method == "median":
        agg = "median"
    elif method == "mean":
        agg = "mean"
    elif method == "tukey":
        agg = lambda x: _tukey_biweight(x.to_numpy())
    else:
        raise ValueError(f"Unknown collapse method: {method!r}")

    out = (
        df.groupby(group_keys, observed=True, dropna=False)
        .agg(
            value=(value_col, agg),
            n_replicates=(value_col, "count"),
            replicate_std=(value_col, "std"),
        )
        .reset_index()
        .rename(columns={"value": value_col})
    )
    # Bring annotation columns along (lineage, pool, moa, target).
    anno_cols = [c for c in ["ccle_name", "primary_tissue", "pool_id", "moa", "target"] if c in long_df.columns]
    if anno_cols:
        anno = (long_df.drop_duplicates("depmap_id")[["depmap_id", *[c for c in anno_cols if c in ("ccle_name", "primary_tissue", "pool_id")]]])
        out = out.merge(anno, on="depmap_id", how="left")
        cmpd_anno = (long_df.drop_duplicates("broad_id")[["broad_id", *[c for c in anno_cols if c in ("moa", "target")]]])
        out = out.merge(cmpd_anno, on="broad_id", how="left")
    out["replicate_cv"] = out["replicate_std"] / out[value_col].abs().replace(0.0, np.nan)
    return out


def _tukey_biweight(x: np.ndarray, c: float = 5.0) -> float:
    """Tukey biweight robust location estimator."""
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    med = np.median(x)
    mad = np.median(np.abs(x - med)) or 1.0
    u = (x - med) / (c * mad)
    w = (1 - u ** 2) ** 2
    w[np.abs(u) >= 1] = 0
    if w.sum() == 0:
        return float(med)
    return float(np.sum(w * x) / np.sum(w))


# -----------------------------------------------------------------------------
# Convenience: primary / secondary pipelines
# -----------------------------------------------------------------------------
def normalize_primary(
    long_df: pd.DataFrame,
    cfg: PrismConfig,
) -> pd.DataFrame:
    """Full primary-screen normalization pipeline.

    log -> DMSO fold-change -> (optional ComBat) -> replicate collapse.
    """
    df = log_transform(long_df, pseudocount=cfg.io.pseudocount)
    df = dmso_fold_change(df)
    if cfg.normalization.combat.enabled:
        df = combat_correct(
            df,
            batch_key="pool_id",
            bio_covariates=cfg.normalization.combat.bio_covariates,
            parametric=cfg.normalization.combat.parametric,
        )
    collapsed = collapse_replicates(df, method=cfg.normalization.replicate_collapse)
    return collapsed


def normalize_secondary(
    long_df: pd.DataFrame,
    cfg: PrismConfig,
    strategy: Literal["spike_in_only", "spike_in_combat"] = "spike_in_combat",
) -> pd.DataFrame:
    """Secondary-screen normalization with strategy switch.

    ``compare_strategies`` in config drives notebook 04 to call both flavours.
    """
    df = log_transform(long_df, pseudocount=cfg.io.pseudocount)
    df = spike_in_normalize(
        df,
        spike_keyword=cfg.normalization.spike_in.identifier_keyword,
        case_insensitive=cfg.normalization.spike_in.case_insensitive,
    )
    df = dmso_fold_change(df)
    if strategy == "spike_in_combat":
        df = combat_correct(
            df,
            batch_key="pool_id",
            bio_covariates=cfg.normalization.combat.bio_covariates,
            parametric=cfg.normalization.combat.parametric,
        )
    collapsed = collapse_replicates(df, method=cfg.normalization.replicate_collapse)
    return collapsed
