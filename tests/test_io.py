"""Tests for prism.io.

Verifies that the loaders parse the bundled file shapes, the wide-to-long
melt + metadata join is consistent, the parquet snapshot is idempotent, and
the canonical long-format schema holds.
"""

from __future__ import annotations

import pandas as pd

from prism import io as prism_io
from prism.io import LONG_SCHEMA


def test_raw_mfi_load_shape(synthetic_cfg):
    df = prism_io.load_raw_mfi(synthetic_cfg, "primary")
    # First column is depmap_id; rest are wells.
    assert df.columns[0] == "depmap_id"
    assert (df.columns[1:] != "depmap_id").all()
    # MFI values are numeric.
    assert pd.api.types.is_numeric_dtype(df[df.columns[1]])


def test_treatment_info_canonical_columns(synthetic_cfg):
    df = prism_io.load_treatment_info(synthetic_cfg, "primary")
    for col in ["column_id", "plate", "well", "broad_id", "compound", "dose_uM", "perturbation_type"]:
        assert col in df.columns, f"missing canonical column: {col}"
    # DMSO has nan dose.
    assert df.loc[df["compound"] == "DMSO", "dose_uM"].isna().all()
    # Treatment compounds carry dose 2.5 in primary.
    trt = df[df["perturbation_type"] == "trt_cp"]
    assert (trt["dose_uM"] == 2.5).all()


def test_build_long_schema_and_join(synthetic_cfg):
    long_df = prism_io.build_long(synthetic_cfg, "primary", log=False)

    # Schema contract
    for col in LONG_SCHEMA:
        assert col in long_df.columns, f"missing schema column: {col}"
    assert list(long_df.columns) == list(LONG_SCHEMA.keys())

    # No row should have NaN mfi after a clean join.
    assert long_df["mfi"].notna().all(), "join produced NaN mfi rows"

    # Cell-line annotation propagated.
    assert long_df["primary_tissue"].notna().any()

    # Pool joined.
    assert long_df["pool_id"].notna().any()

    # Controls present.
    assert (long_df["perturbation_type"] == "vehicle_control").any()
    assert (long_df["perturbation_type"] == "positive_control").any()
    assert (long_df["perturbation_type"] == "trt_cp").any()


def test_build_long_secondary_has_dose_response(synthetic_cfg):
    long_df = prism_io.build_long(synthetic_cfg, "secondary", log=False)
    # Treatment wells should span multiple distinct doses.
    trt = long_df[long_df["perturbation_type"] == "trt_cp"]
    assert trt["dose_uM"].nunique() >= 4


def test_snapshot_writes_parquet_and_is_idempotent(synthetic_cfg, tmp_path):
    paths1 = prism_io.snapshot(synthetic_cfg)
    for screen, p in paths1.items():
        assert p.exists(), f"missing parquet for {screen}"
        # Sanity: parquet round-trips with the long schema.
        df = prism_io.load_long(synthetic_cfg, screen)
        for col in LONG_SCHEMA:
            assert col in df.columns

    # Second call should be a cache hit (no error, same paths).
    paths2 = prism_io.snapshot(synthetic_cfg)
    assert paths1 == paths2


def test_subsample_applied_when_enabled(synthetic_cfg):
    synthetic_cfg.io.subsample.enabled = True
    synthetic_cfg.io.subsample.n_compounds = 2
    synthetic_cfg.io.subsample.n_cell_lines = 4
    long_df = prism_io.build_long(synthetic_cfg, "primary", log=False)
    # Treatment compound count should respect subsampling (controls excluded).
    trt = long_df[long_df["perturbation_type"] == "trt_cp"]
    assert trt["broad_id"].nunique() <= 2
    assert long_df["depmap_id"].nunique() <= 4
