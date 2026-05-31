"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from prism.config import PrismConfig, reset_config_cache

from tests.fixtures.synthetic import make_bundle


@pytest.fixture
def synthetic_bundle(tmp_path: Path) -> Path:
    raw_dir = tmp_path / "raw"
    make_bundle(raw_dir, seed=7)
    return raw_dir


@pytest.fixture
def synthetic_cfg(tmp_path: Path, synthetic_bundle: Path) -> PrismConfig:
    """A PrismConfig pointed at the synthetic bundle in a tmp dir.

    We render a YAML at runtime and load it, mirroring the real loader path so
    test paths exercise the same validation logic.
    """
    interim = tmp_path / "data" / "interim"
    processed = tmp_path / "data" / "processed"
    outputs = tmp_path / "outputs"
    logs = outputs / "logs"
    for d in (interim, processed, outputs, logs):
        d.mkdir(parents=True, exist_ok=True)

    cfg_dict = {
        "seed": 42,
        "paths": {
            "raw": str(synthetic_bundle),
            "interim": str(interim),
            "processed": str(processed),
            "outputs": str(outputs),
            "logs": str(logs),
        },
        "io": {"parquet_compression": "zstd", "pseudocount": 1.0, "chunk_size_rows": 1000, "pyarrow_engine": True,
               "subsample": {"enabled": False, "n_compounds": 20, "n_cell_lines": 30}},
        "qc": {
            "primary": {"min_zprime": 0.0, "mad_outlier_k": 5.0, "min_dynamic_range_log2": 0.5,
                         "min_dmso_wells_per_plate": 2, "min_ssmd": 1.0},
            "secondary": {"min_zprime": 0.0, "mad_outlier_k": 5.0, "spike_in_cv_max": 0.5},
        },
        "normalization": {"replicate_collapse": "median",
                          "spike_in": {"identifier_keyword": "spike", "case_insensitive": True},
                          "combat": {"enabled": False, "bio_covariates": [], "parametric": True},
                          "compare_strategies": False},
        "hit_calling": {"viability_threshold": 0.7, "robust_z_threshold": -2.0,
                        "min_replicate_concordance": 0.5,
                        "reproducibility_metric": "spearman_replicate"},
        "triage": {"selectivity_proxy": "frac_lines_below_viability_0.5",
                   "pan_tox_threshold": 0.8, "agreement_metric": "f1"},
        "dose_response": {"model": "4PL", "ic50_bounds_uM": [1e-4, 1e3], "hill_bounds": [0.1, 10.0],
                          "top_bounds": [0.5, 1.5], "bottom_bounds": [-0.2, 1.2], "restarts": 2,
                          "min_r2": 0.7, "min_points_above_threshold": 2, "parallel_jobs": 1,
                          "paper_style_auc": {"enabled": True, "dose_range_uM": [0.00061, 10.0]}},
        "selectivity": {"auc_active_cutoff": 0.7, "bimodality_dip_p": 0.05,
                        "max_fraction_killed_for_selective": 0.5, "min_active_lines": 2},
        "biomarkers": {"fdr_method": "bh", "fdr_alpha": 0.1, "confounders": ["lineage"],
                       "min_variance": 1e-3, "expression_log_transform": False,
                       "test_method": "ols", "top_n_features_to_report": 25},
        "modeling": {
            "cv_splits": 3, "group_key": "lineage", "random_state": 42,
            "models": {
                "elasticnet": {"l1_ratio_grid": [0.5], "alpha_grid": [0.1, 1.0], "max_iter": 1000},
                "xgboost": {"n_estimators": 50, "max_depth": 3, "learning_rate": 0.1,
                            "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.0, "reg_lambda": 1.0},
            },
            "preprocessing": {"variance_threshold": 1e-3, "univariate_k": 50, "standardize": True},
            "reporting": {"top_n_features": 5, "stability_jaccard_n": 10},
        },
        "moa": {"enrichment_test": "hypergeometric", "min_gene_set_size": 5,
                "max_gene_set_size": 500, "enrichment_fdr_alpha": 0.1},
        "prioritization": {
            "weights": {"selectivity": 0.35, "biomarker_strength": 0.25,
                        "mechanism_confidence": 0.20, "clinical_phase": 0.20},
            "clinical_phase_scores": {"Launched": 1.0, "Phase 3": 0.85, "Phase 2": 0.65,
                                       "Phase 1": 0.45, "Preclinical": 0.20, "Unknown": 0.10},
        },
        "logging": {"level": "INFO",
                    "format": "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                    "date_format": "%Y-%m-%d %H:%M:%S", "to_file": False},
    }

    cfg_path = tmp_path / "config.yaml"
    with open(cfg_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg_dict, f)

    reset_config_cache()
    cfg = PrismConfig(**cfg_dict)
    return cfg
