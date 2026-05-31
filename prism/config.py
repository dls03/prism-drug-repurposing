"""Typed configuration loader.

A single pydantic model captures every threshold the framework uses.
Configs are loaded from YAML files and an optional override path provided
via the ``PRISM_CONFIG`` environment variable. The override is shallow-merged
on top of the default, so debug.yaml only needs the keys it changes.

Access pattern:

    from prism import get_config
    cfg = get_config()
    threshold = cfg.hit_calling.viability_threshold

No module is allowed to import a hardcoded threshold; this is the single source.
"""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "PrismConfig",
    "load_config",
    "get_config",
    "reset_config_cache",
]

# Path to default config relative to project root.
_DEFAULT_CONFIG_REL = "configs/default.yaml"
_PROJECT_ROOT = Path(__file__).resolve().parents[1]


# -----------------------------------------------------------------------------
# Sub-models. We keep them flat-ish so notebooks can see threshold names directly.
# `extra="forbid"` everywhere catches typos in YAML before they silently break a run.
# -----------------------------------------------------------------------------
class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=False)


class PathsConfig(_Base):
    raw: str
    interim: str
    processed: str
    outputs: str
    logs: str


class IOSubsampleConfig(_Base):
    enabled: bool = False
    n_compounds: int = 20
    n_cell_lines: int = 30


class IOConfig(_Base):
    parquet_compression: str = "zstd"
    pseudocount: float = 1.0
    chunk_size_rows: int = 250_000
    pyarrow_engine: bool = True
    subsample: IOSubsampleConfig = Field(default_factory=IOSubsampleConfig)


class QCScreenConfig(_Base):
    min_zprime: float
    min_ssmd: float | None = None
    mad_outlier_k: float
    min_dynamic_range_log2: float | None = None
    min_dmso_wells_per_plate: int | None = None
    spike_in_cv_max: float | None = None


class QCConfig(_Base):
    primary: QCScreenConfig
    secondary: QCScreenConfig


class CombatConfig(_Base):
    enabled: bool = True
    bio_covariates: list[str] = Field(default_factory=lambda: ["compound", "dose_uM"])
    parametric: bool = True


class SpikeInConfig(_Base):
    identifier_keyword: str = "spike"
    case_insensitive: bool = True


class NormalizationConfig(_Base):
    replicate_collapse: str = "median"
    spike_in: SpikeInConfig = Field(default_factory=SpikeInConfig)
    combat: CombatConfig = Field(default_factory=CombatConfig)
    compare_strategies: bool = True


class HitCallingConfig(_Base):
    viability_threshold: float
    robust_z_threshold: float
    min_replicate_concordance: float
    reproducibility_metric: str = "spearman_replicate"


class TriageConfig(_Base):
    selectivity_proxy: str
    pan_tox_threshold: float
    agreement_metric: str = "f1"


class PaperAUCConfig(_Base):
    enabled: bool = True
    dose_range_uM: tuple[float, float] = (0.00061, 10.0)


class DoseResponseConfig(_Base):
    model: str = "4PL"
    ic50_bounds_uM: tuple[float, float]
    hill_bounds: tuple[float, float]
    top_bounds: tuple[float, float]
    bottom_bounds: tuple[float, float]
    restarts: int = 3
    min_r2: float = 0.7
    min_points_above_threshold: int = 2
    parallel_jobs: int = -1
    # Cap on least_squares function evaluations per restart. A 4-param fit on a
    # handful of dose points converges in well under 100 evals; the cap only
    # bounds curves that will not fit anyway (they end up bad_fit/flat). Keeping
    # it modest avoids non-converging curves burning thousands of evals each.
    max_nfev: int = 400
    paper_style_auc: PaperAUCConfig = Field(default_factory=PaperAUCConfig)


class SelectivityConfig(_Base):
    auc_active_cutoff: float
    bimodality_dip_p: float
    max_fraction_killed_for_selective: float
    min_active_lines: int


class BiomarkersConfig(_Base):
    fdr_method: str = "bh"
    fdr_alpha: float = 0.1
    confounders: list[str] = Field(default_factory=lambda: ["lineage"])
    min_variance: float = 1e-3
    expression_log_transform: bool = False
    test_method: str = "ols"
    top_n_features_to_report: int = 25


class ElasticNetConfig(_Base):
    l1_ratio_grid: list[float]
    alpha_grid: list[float]
    max_iter: int = 5000


class XGBoostConfig(_Base):
    n_estimators: int = 500
    max_depth: int = 4
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    reg_alpha: float = 0.0
    reg_lambda: float = 1.0


class ModelsConfig(_Base):
    elasticnet: ElasticNetConfig
    xgboost: XGBoostConfig


class PreprocessingConfig(_Base):
    variance_threshold: float = 1e-3
    univariate_k: int = 2000
    standardize: bool = True


class ReportingConfig(_Base):
    top_n_features: int = 25
    stability_jaccard_n: int = 50


class ModelingConfig(_Base):
    cv_splits: int = 5
    group_key: str = "lineage"
    random_state: int = 42
    models: ModelsConfig
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    reporting: ReportingConfig = Field(default_factory=ReportingConfig)


class MOAConfig(_Base):
    enrichment_test: str = "hypergeometric"
    min_gene_set_size: int = 5
    max_gene_set_size: int = 500
    enrichment_fdr_alpha: float = 0.1


class PrioritizationWeights(_Base):
    selectivity: float
    biomarker_strength: float
    mechanism_confidence: float
    clinical_phase: float


class PrioritizationConfig(_Base):
    weights: PrioritizationWeights
    clinical_phase_scores: dict[str, float]


class LoggingConfig(_Base):
    level: str = "INFO"
    format: str = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
    date_format: str = "%Y-%m-%d %H:%M:%S"
    to_file: bool = True


class PrismConfig(_Base):
    """Top-level frozen configuration object passed to every module."""

    seed: int = 42
    paths: PathsConfig
    io: IOConfig = Field(default_factory=IOConfig)
    qc: QCConfig
    normalization: NormalizationConfig = Field(default_factory=NormalizationConfig)
    hit_calling: HitCallingConfig
    triage: TriageConfig
    dose_response: DoseResponseConfig
    selectivity: SelectivityConfig
    biomarkers: BiomarkersConfig = Field(default_factory=BiomarkersConfig)
    modeling: ModelingConfig
    moa: MOAConfig = Field(default_factory=MOAConfig)
    prioritization: PrioritizationConfig
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @property
    def project_root(self) -> Path:
        return _PROJECT_ROOT


# -----------------------------------------------------------------------------
# Loader with shallow-merge override
# -----------------------------------------------------------------------------
_CACHED: PrismConfig | None = None


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursive dict merge. ``override`` takes precedence; lists are replaced, not concatenated."""
    out = deepcopy(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(
    default_path: str | Path | None = None,
    override_path: str | Path | None = None,
) -> PrismConfig:
    """Load and validate config, applying optional override on top of default.

    Resolution order for ``override_path``:
      1. explicit argument
      2. ``PRISM_CONFIG`` env var
      3. None (default only)
    """
    default_path = Path(default_path) if default_path else _PROJECT_ROOT / _DEFAULT_CONFIG_REL
    if override_path is None:
        env = os.environ.get("PRISM_CONFIG")
        if env:
            override_path = Path(env)

    base = _load_yaml(default_path)
    if override_path is not None:
        override = _load_yaml(Path(override_path))
        merged = _deep_merge(base, override)
    else:
        merged = base

    return PrismConfig(**merged)


def get_config() -> PrismConfig:
    """Return a process-level cached config instance.

    Use :func:`reset_config_cache` to force a reload (e.g. in tests).
    """
    global _CACHED
    if _CACHED is None:
        _CACHED = load_config()
    return _CACHED


def reset_config_cache() -> None:
    global _CACHED
    _CACHED = None
