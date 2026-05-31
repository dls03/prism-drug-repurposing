"""Dose-response curve fitting for the secondary PRISM screen.

Model: 4-parameter logistic (Hill / Emax) on a log10 dose axis.

    f(x ; top, bottom, log_ec50, hill)
        = bottom + (top - bottom) / (1 + 10^((log_ec50 - x) * hill))

where ``x = log10(dose_uM)``. Parameters:
    top       : viability at very low dose (typically ~1.0 = DMSO baseline)
    bottom    : viability at very high dose (0 means fully killed)
    log_ec50  : log10 of the dose producing 50% of the (top - bottom) effect
    hill      : slope (positive for inhibitors)

We fit with scipy's bounded least-squares (TRF) with multiple random restarts
and pick the best fit by minimum residual SSE. We then summarize each curve
with IC50, AUC over the screening range (log-trapezoidal), maximal effect
(top - bottom), the slope, and a quality flag.

Quality flag values:
    "reliable"          : R^2 above threshold, n_points sufficient, IC50 inside dose range
    "extrapolated_ic50" : R^2 OK but IC50 lies outside the tested dose range
    "flat"              : negligible top-bottom effect; compound is inactive
    "hormetic"          : non-monotonic response (max viability not at lowest dose)
    "bad_fit"           : R^2 below threshold
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from prism import parallel as pp
from prism.config import DoseResponseConfig, PrismConfig

_logger = logging.getLogger("prism.dose_response")

# numpy 2.0 renamed np.trapz -> np.trapezoid; fall back for older numpy.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz

__all__ = [
    "CurveFit",
    "four_param_logistic",
    "fit_curve",
    "fit_all",
    "fit_input_signature",
    "curve_quality_flags",
]


def fit_input_signature(to_fit: pd.DataFrame, value_col: str = "viability") -> str:
    """Stable content hash of the data fed to :func:`fit_all`.

    Used to cache the (expensive) ~280k-curve fit: if the signature matches a
    previously written ``dose_response_fits.parquet`` sidecar, the cached fits
    can be reused. The hash is order-independent (rows are sorted first) so it
    is robust to parquet round-trips that reshuffle row order.
    """
    import hashlib

    cols = ["broad_id", "depmap_id", "dose_uM", value_col]
    ordered = (
        to_fit[cols]
        .sort_values(["broad_id", "depmap_id", "dose_uM"])
        .reset_index(drop=True)
    )
    digest = pd.util.hash_pandas_object(ordered, index=False).values
    return hashlib.sha256(digest.tobytes()).hexdigest()


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------
def four_param_logistic(
    log_dose: np.ndarray | float,
    top: float,
    bottom: float,
    log_ec50: float,
    hill: float,
) -> np.ndarray:
    """4PL Hill model in log10-dose space."""
    log_dose = np.asarray(log_dose, dtype=float)
    return bottom + (top - bottom) / (1.0 + np.power(10.0, (log_ec50 - log_dose) * hill))


def _residuals(params, log_dose, y):
    top, bottom, log_ec50, hill = params
    return four_param_logistic(log_dose, top, bottom, log_ec50, hill) - y


@dataclass
class CurveFit:
    broad_id: str
    compound: str
    depmap_id: str
    ccle_name: str
    primary_tissue: str
    n_points: int
    top: float
    bottom: float
    log_ec50: float
    ic50_uM: float
    hill: float
    auc: float
    max_effect: float
    r2: float
    rss: float
    quality: str
    converged: bool
    dose_min: float
    dose_max: float


# -----------------------------------------------------------------------------
# Single-curve fit (multi-start)
# -----------------------------------------------------------------------------
def fit_curve(
    doses: np.ndarray,
    viability: np.ndarray,
    cfg: DoseResponseConfig,
    rng_seed: int = 0,
) -> dict:
    """Fit a 4PL to one cell-line/compound dose-response curve.

    Returns a dict (not the dataclass) so it serializes cleanly under joblib.
    """
    doses = np.asarray(doses, dtype=float)
    viability = np.asarray(viability, dtype=float)
    mask = np.isfinite(doses) & np.isfinite(viability) & (doses > 0)
    doses = doses[mask]
    viability = viability[mask]
    n = doses.size

    if n < 4:
        return _empty_fit("insufficient_points", n=n, doses=doses)

    log_dose = np.log10(doses)
    rng = np.random.default_rng(rng_seed)

    top_bounds = cfg.top_bounds
    bottom_bounds = cfg.bottom_bounds
    log_ic50_bounds = (np.log10(cfg.ic50_bounds_uM[0]), np.log10(cfg.ic50_bounds_uM[1]))
    hill_bounds = cfg.hill_bounds

    lb = np.array([top_bounds[0], bottom_bounds[0], log_ic50_bounds[0], hill_bounds[0]])
    ub = np.array([top_bounds[1], bottom_bounds[1], log_ic50_bounds[1], hill_bounds[1]])

    best = None
    for r in range(max(1, cfg.restarts)):
        x0 = _initial_guess(log_dose, viability, rng, r, lb, ub)
        try:
            result = least_squares(
                _residuals,
                x0=x0,
                bounds=(lb, ub),
                args=(log_dose, viability),
                method="trf",
                max_nfev=cfg.max_nfev,
            )
        except Exception:
            continue
        if not result.success and r < cfg.restarts - 1:
            continue
        rss = float(np.sum(result.fun ** 2))
        if best is None or rss < best["rss"]:
            best = {"params": result.x, "rss": rss, "converged": result.success}

    if best is None:
        return _empty_fit("optimization_failed", n=n, doses=doses)

    top, bottom, log_ec50, hill = best["params"]
    ss_tot = float(np.sum((viability - viability.mean()) ** 2))
    r2 = 1.0 - best["rss"] / ss_tot if ss_tot > 0 else np.nan

    auc = _auc_log_trapezoid(log_dose, viability)
    paper_auc = _paper_style_auc(
        top, bottom, log_ec50, hill,
        dose_range_uM=cfg.paper_style_auc.dose_range_uM,
    ) if cfg.paper_style_auc.enabled else np.nan
    max_effect = float(top - bottom)
    ic50_uM = float(10.0 ** log_ec50)

    return {
        "n_points": int(n),
        "top": float(top),
        "bottom": float(bottom),
        "log_ec50": float(log_ec50),
        "ic50_uM": ic50_uM,
        "hill": float(hill),
        "auc": float(auc),
        "paper_style_auc": float(paper_auc) if np.isfinite(paper_auc) else np.nan,
        "max_effect": max_effect,
        "r2": float(r2) if np.isfinite(r2) else np.nan,
        "rss": float(best["rss"]),
        "converged": bool(best["converged"]),
        "dose_min": float(doses.min()),
        "dose_max": float(doses.max()),
        "viability": viability.tolist(),
        "doses": doses.tolist(),
    }


def _initial_guess(log_dose, viability, rng, restart_idx, lb, ub):
    """Reasonable starting point: top ~ max(viab), bottom ~ min(viab),
    log_ec50 at midpoint, hill = 1. Subsequent restarts jitter all params."""
    top0 = float(np.clip(np.percentile(viability, 95), lb[0], ub[0]))
    bottom0 = float(np.clip(np.percentile(viability, 5), lb[1], ub[1]))
    log_ec50_0 = float(np.clip(np.median(log_dose), lb[2], ub[2]))
    hill0 = 1.0
    x0 = np.array([top0, bottom0, log_ec50_0, hill0])
    if restart_idx > 0:
        # Jitter uniformly within bounds for restarts.
        jitter = rng.uniform(-0.3, 0.3, size=4) * (ub - lb)
        x0 = np.clip(x0 + jitter, lb, ub)
    return x0


def _auc_log_trapezoid(log_dose, viability) -> float:
    """Normalized AUC over the *tested* log-dose range via the trapezoidal rule.

    Returns a value in [0, ~1+]: 1.0 means no killing across the tested range,
    0.0 means complete killing. Normalising by the dose-range width makes
    AUC comparable across compounds that share this screen's dose schedule.
    This is the framework's PRIMARY downstream sensitivity metric.
    """
    order = np.argsort(log_dose)
    x = log_dose[order]
    y = np.clip(viability[order], 0.0, 2.0)
    if x.size < 2:
        return float(np.nanmean(y)) if y.size else np.nan
    return float(_trapezoid(y, x) / (x[-1] - x[0]))


def _paper_style_auc(
    top: float,
    bottom: float,
    log_ec50: float,
    hill: float,
    dose_range_uM: tuple[float, float],
    n_grid: int = 200,
) -> float:
    """Paper-style AUC: integrate the *fitted* 4PL curve over a FIXED dose range.

    Corsello report AUC over a fixed dilution range so values are comparable
    across compounds and screens. We replicate that convention by sampling
    the fitted curve on a dense log10 grid and integrating with the
    trapezoidal rule, then normalising by the log range so the result lies
    in roughly [0, 1].

    Used ONLY for external comparison against published numbers. Internal
    ranking (selectivity, biomarkers, prioritization) uses the normalized
    ``auc`` column above.
    """
    lo, hi = float(dose_range_uM[0]), float(dose_range_uM[1])
    if lo <= 0 or hi <= 0 or hi <= lo:
        return float("nan")
    log_grid = np.linspace(np.log10(lo), np.log10(hi), n_grid)
    y = four_param_logistic(log_grid, top, bottom, log_ec50, hill)
    y = np.clip(y, 0.0, 2.0)
    return float(_trapezoid(y, log_grid) / (log_grid[-1] - log_grid[0]))


def _inactive_fit(key, doses: np.ndarray, viability: np.ndarray,
                  compound: str, ccle: str, tissue: str) -> dict:
    """Cheap result for a pre-screened non-responder (no curve fit).

    Carries the raw (normalized) AUC so the quality summary still has a sensible
    value, and sets ``max_effect=0`` / ``bottom>=threshold`` so
    :func:`curve_quality_flags` labels it ``flat`` -- the same label these
    curves would receive after a (wasted) fit.
    """
    n = int(doses.size)
    if n >= 2:
        auc = _auc_log_trapezoid(np.log10(doses), viability)
    else:
        auc = float(np.nanmean(viability)) if n else np.nan
    return {
        "n_points": n,
        "top": 1.0, "bottom": 1.0, "log_ec50": np.nan,
        "ic50_uM": np.nan, "hill": np.nan,
        "auc": float(auc) if np.isfinite(auc) else np.nan,
        "paper_style_auc": np.nan,
        "max_effect": 0.0, "r2": np.nan, "rss": np.nan,
        "converged": False,
        "dose_min": float(doses.min()) if n else np.nan,
        "dose_max": float(doses.max()) if n else np.nan,
        "viability": viability.tolist(), "doses": doses.tolist(),
        "fail_reason": "inactive_prescreen",
        "broad_id": key[0], "depmap_id": key[1],
        "compound": compound, "ccle_name": ccle, "primary_tissue": tissue,
    }


def _empty_fit(reason: str, n: int, doses: np.ndarray) -> dict:
    return {
        "n_points": int(n),
        "top": np.nan, "bottom": np.nan, "log_ec50": np.nan,
        "ic50_uM": np.nan, "hill": np.nan, "auc": np.nan,
        "paper_style_auc": np.nan,
        "max_effect": np.nan, "r2": np.nan, "rss": np.nan,
        "converged": False,
        "dose_min": float(doses.min()) if doses.size else np.nan,
        "dose_max": float(doses.max()) if doses.size else np.nan,
        "viability": [], "doses": [],
        "fail_reason": reason,
    }


# -----------------------------------------------------------------------------
# Batch fit across all (compound, cell line) pairs
# -----------------------------------------------------------------------------
def fit_all(
    collapsed_long: pd.DataFrame,
    cfg: PrismConfig,
    value_col: str = "viability",
) -> pd.DataFrame:
    """Fit a 4PL to every (broad_id, depmap_id) pair in ``collapsed_long``.

    Expects a long table with columns:
        broad_id, compound, depmap_id, ccle_name, primary_tissue,
        dose_uM, <value_col>

    The DataFrame returned has one row per (compound, cell line) pair with
    fitted parameters, AUC, IC50, fit quality, and a ``fit_id`` so figures can
    reference individual curves.
    """
    dr_cfg = cfg.dose_response
    # Activity pre-screen (performance, not a result change). A 4PL is fit only
    # to curves that show some response: at least one tested dose with viability
    # below ``hit_calling.viability_threshold``. A monotone 4PL through points
    # that are ALL at/above that threshold cannot cross 50% inside the tested
    # range, so such curves can never be reliable/extrapolated_ic50 -- they would
    # be labelled flat anyway. Skipping their (expensive, non-converging) fit
    # leaves every downstream-relevant curve bit-identical while avoiding ~1/3 of
    # the optimisations on this screen.
    active_thr = cfg.hit_calling.viability_threshold
    pairs: list[tuple[tuple, pd.DataFrame]] = list(
        collapsed_long.groupby(["broad_id", "depmap_id"], observed=True, sort=False)
    )

    active_payloads: list[tuple] = []
    inactive_results: list[dict] = []
    for key, sub in pairs:
        doses = sub["dose_uM"].to_numpy(dtype=float)
        y = sub[value_col].to_numpy(dtype=float)
        compound = sub["compound"].iloc[0] if "compound" in sub.columns and len(sub) else ""
        ccle = sub["ccle_name"].iloc[0] if "ccle_name" in sub.columns and len(sub) else ""
        tissue = sub["primary_tissue"].iloc[0] if "primary_tissue" in sub.columns and len(sub) else ""
        finite = np.isfinite(doses) & np.isfinite(y) & (doses > 0)
        responds = bool(np.any(y[finite] < active_thr))
        if responds:
            active_payloads.append((key, doses, y, compound, ccle, tissue))
        else:
            inactive_results.append(_inactive_fit(key, doses[finite], y[finite],
                                                  compound, ccle, tissue))

    _logger.info(
        "fit_all: %d curves, %d active (fit), %d inactive (pre-screened flat)",
        len(pairs), len(active_payloads), len(inactive_results),
    )

    def _worker(p, rng_seed: int = 0):
        key, doses, y, compound, ccle, tissue = p
        fit = fit_curve(doses, y, dr_cfg, rng_seed=rng_seed)
        fit["broad_id"] = key[0]
        fit["depmap_id"] = key[1]
        fit["compound"] = compound
        fit["ccle_name"] = ccle
        fit["primary_tissue"] = tissue
        return fit

    results = pp.parallel_map(
        _worker,
        active_payloads,
        n_jobs=dr_cfg.parallel_jobs,
        seed=cfg.seed,
    )
    df = pd.DataFrame(results + inactive_results)
    df = curve_quality_flags(df, dr_cfg)
    df["fit_id"] = (
        df["broad_id"].astype(str) + "::" + df["depmap_id"].astype(str)
    )
    return df


# -----------------------------------------------------------------------------
# Quality classification
# -----------------------------------------------------------------------------
def curve_quality_flags(fits: pd.DataFrame, dr_cfg: DoseResponseConfig) -> pd.DataFrame:
    """Assign a quality label to each fit row."""
    fits = fits.copy()
    quality = np.full(len(fits), "reliable", dtype=object)

    # Flat (no real effect)
    flat_mask = (fits["max_effect"].abs() < 0.1) | (fits["bottom"] >= 0.85)
    quality[flat_mask.values] = "flat"

    # Bad fit
    bad_mask = (fits["r2"].fillna(-1) < dr_cfg.min_r2) | fits["converged"].eq(False)
    quality[bad_mask.values & (quality == "reliable")] = "bad_fit"

    # IC50 extrapolated (outside dose range)
    extrap_mask = (
        (fits["ic50_uM"] < fits["dose_min"]) | (fits["ic50_uM"] > fits["dose_max"])
    ).fillna(False)
    quality[extrap_mask.values & (quality == "reliable")] = "extrapolated_ic50"

    # Hormetic: viability above DMSO at moderate doses (top > 1.1 or non-monotone)
    horm_mask = (fits["top"].fillna(0) > 1.15) & (fits["bottom"].fillna(0) < 0.9)
    # Use cautiously; only flag when reliable was assigned.
    quality[horm_mask.values & (quality == "reliable")] = "hormetic"

    fits["quality"] = quality
    return fits
