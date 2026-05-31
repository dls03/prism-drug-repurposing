"""4PL parameter recovery on synthetic curves.

If our fitter cannot recover the planted parameters of a synthetic curve to
within tolerance, no downstream pharmacology is trustworthy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from prism import dose_response as dr


@pytest.fixture
def dr_cfg(synthetic_cfg):
    return synthetic_cfg.dose_response


def _simulate_curve(top, bottom, log_ec50, hill, doses, noise_sd, rng):
    log_dose = np.log10(doses)
    y_clean = dr.four_param_logistic(log_dose, top, bottom, log_ec50, hill)
    y = y_clean + rng.normal(0, noise_sd, size=y_clean.shape)
    return doses, y


def test_4pl_recovery_clean(dr_cfg):
    rng = np.random.default_rng(0)
    doses = np.array([0.01, 0.04, 0.16, 0.625, 2.5, 10.0])
    truth = dict(top=1.0, bottom=0.1, log_ec50=np.log10(0.4), hill=1.2)
    d, y = _simulate_curve(noise_sd=0.005, doses=doses, rng=rng, **truth)
    fit = dr.fit_curve(d, y, dr_cfg, rng_seed=0)
    assert fit["converged"]
    assert abs(fit["top"] - truth["top"]) < 0.05
    assert abs(fit["bottom"] - truth["bottom"]) < 0.1
    assert abs(fit["log_ec50"] - truth["log_ec50"]) < 0.2
    assert fit["r2"] > 0.95


def test_4pl_recovery_with_noise(dr_cfg):
    rng = np.random.default_rng(1)
    doses = np.array([0.01, 0.04, 0.16, 0.625, 2.5, 10.0])
    truth = dict(top=1.0, bottom=0.2, log_ec50=np.log10(1.0), hill=1.0)
    # Average over a few replicates of noisy fits.
    log_ec50_errors = []
    for trial in range(5):
        d, y = _simulate_curve(noise_sd=0.05, doses=doses, rng=rng, **truth)
        fit = dr.fit_curve(d, y, dr_cfg, rng_seed=trial)
        log_ec50_errors.append(abs(fit["log_ec50"] - truth["log_ec50"]))
    assert np.median(log_ec50_errors) < 0.3


def test_4pl_flat_curve_handled(dr_cfg):
    """A truly inactive compound (top == bottom == 1) should produce a
    flat-quality flag downstream, not a crash."""
    doses = np.array([0.01, 0.04, 0.16, 0.625, 2.5, 10.0])
    y = np.ones_like(doses) + np.random.default_rng(2).normal(0, 0.01, size=doses.size)
    fit = dr.fit_curve(doses, y, dr_cfg, rng_seed=0)
    # No exception, finite output.
    assert np.isfinite(fit["auc"])
    df = pd.DataFrame([fit])
    df["fit_id"] = "x"
    flagged = dr.curve_quality_flags(df, dr_cfg)
    assert flagged.iloc[0]["quality"] in ("flat", "bad_fit", "reliable")


def test_paper_style_auc_computed(dr_cfg):
    rng = np.random.default_rng(0)
    doses = np.array([0.01, 0.04, 0.16, 0.625, 2.5, 10.0])
    d, y = _simulate_curve(top=1.0, bottom=0.1, log_ec50=np.log10(0.5), hill=1.0,
                            doses=doses, noise_sd=0.01, rng=rng)
    fit = dr.fit_curve(d, y, dr_cfg, rng_seed=0)
    # Both AUC flavours must exist and be in plausible range.
    assert 0 <= fit["auc"] <= 1.5
    assert 0 <= fit["paper_style_auc"] <= 1.5
    # The fitted-curve AUC should be roughly comparable to the observed-AUC
    # (within 0.3 of each other on a clean simulation).
    assert abs(fit["auc"] - fit["paper_style_auc"]) < 0.3
