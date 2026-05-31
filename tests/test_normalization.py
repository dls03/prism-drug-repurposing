"""Tests for prism.normalization.

Focus:
    * log-transform idempotence
    * DMSO fold-change yields viability ~ 1 for DMSO wells
    * Replicate collapse with one replicate is identity
    * Scale invariance of viability under global MFI rescaling
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from prism import io as prism_io
from prism import normalization as norm


def test_log_transform_idempotent(synthetic_cfg):
    df = prism_io.build_long(synthetic_cfg, "primary", log=False)
    a = norm.log_transform(df)
    b = norm.log_transform(a)
    assert (a["log2_mfi"] - b["log2_mfi"]).abs().max() == 0.0


def test_dmso_fold_change_viability_centred_on_one(synthetic_cfg):
    df = prism_io.build_long(synthetic_cfg, "primary", log=False)
    out = norm.dmso_fold_change(df)
    dmso = out[out["perturbation_type"].eq("vehicle_control")]
    # DMSO wells should sit very near viability=1 after fold-change normalization.
    med = float(dmso["viability"].median())
    assert 0.85 <= med <= 1.15, f"DMSO median viability drift: {med}"


def test_scale_invariance_of_viability(synthetic_cfg):
    """Scaling all raw MFI by a constant must leave viability unchanged."""
    df = prism_io.build_long(synthetic_cfg, "primary", log=False)
    out1 = norm.dmso_fold_change(df)
    df2 = df.copy()
    df2["mfi"] = df2["mfi"] * 17.3
    out2 = norm.dmso_fold_change(df2)
    diff = (out1["viability"].to_numpy() - out2["viability"].to_numpy())
    diff = diff[np.isfinite(diff)]
    # Identical up to floating-point noise from log2(pseudocount).
    assert np.nanmedian(np.abs(diff)) < 1e-3


def test_collapse_single_replicate_is_identity(synthetic_cfg):
    df = prism_io.build_long(synthetic_cfg, "primary", log=False)
    df = norm.dmso_fold_change(df)
    trt = df[df["perturbation_type"].eq("trt_cp")]
    # Take a single (compound, cell line, dose) sample and verify median collapse equals it.
    grp = trt.groupby(["broad_id", "depmap_id", "dose_uM"], observed=True).first().reset_index()
    grp["compound"] = "x"
    grp["screen"] = "primary"
    grp["perturbation_type"] = "trt_cp"
    collapsed = norm.collapse_replicates(grp, method="median", value_col="viability")
    assert (collapsed["n_replicates"] == 1).all()
    # The value column must equal the input value column.
    merged = grp[["broad_id", "depmap_id", "dose_uM", "viability"]].merge(
        collapsed[["broad_id", "depmap_id", "dose_uM", "viability"]],
        on=["broad_id", "depmap_id", "dose_uM"], suffixes=("_in", "_out"),
    )
    assert (merged["viability_in"] - merged["viability_out"]).abs().max() < 1e-9


def test_spike_in_noop_logs_warning(synthetic_cfg, caplog):
    """Synthetic bundle has no spike-in rows; spike_in_normalize should be a
    no-op and emit a WARNING."""
    df = prism_io.build_long(synthetic_cfg, "primary", log=False)
    df = norm.log_transform(df)
    import logging
    with caplog.at_level(logging.WARNING, logger="prism.normalization"):
        out = norm.spike_in_normalize(df, spike_keyword="spike", case_insensitive=True)
    assert any("no spike-in rows matched" in rec.message for rec in caplog.records)
    # No-op: log2_mfi unchanged.
    assert (df["log2_mfi"].to_numpy() == out["log2_mfi"].to_numpy()).all()
