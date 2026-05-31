"""Predictive modeling of compound sensitivity from cell-line molecular features.

Two models are compared on identical splits:
    ElasticNet   : interpretable linear baseline (sparse coefficients).
    XGBoost      : higher-capacity nonlinear model (gain-based importance).

Both run under ``GroupKFold`` keyed on lineage so no tissue appears in both
the training and test folds. Inside every fit, the pipeline performs:

    VarianceThreshold  ->  SelectKBest (f_regression)  ->  StandardScaler  ->  estimator

CRITICAL CONTRACT: feature selection and standardisation are fit ONLY on the
training rows of each fold. This is enforced by composing them inside an
``sklearn.pipeline.Pipeline`` and never calling ``fit_transform`` on the full
matrix outside cross-validation. Future readers: if you refactor this, the
leakage invariant must be preserved or the reported metrics become invalid.

After cross-validation we compare:
    1. Performance stability  : mean and IQR of R^2 across folds.
    2. Feature importance     : per-fold importance matrix, then within-model
                                rank-correlation and across-model Jaccard
                                overlap of top-N features.
    3. Biological plausibility: joining top features against nominal compound
                                target and curated gene sets (handled in
                                notebook 07 with the moa module).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_regression
from sklearn.linear_model import ElasticNetCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr

from prism.config import ModelingConfig

__all__ = [
    "CVResult",
    "build_pipeline",
    "cross_validate_grouped",
    "compare_models",
]


# -----------------------------------------------------------------------------
# Result containers
# -----------------------------------------------------------------------------
@dataclass
class CVResult:
    model_name: str
    fold_r2: np.ndarray
    fold_rmse: np.ndarray
    fold_spearman: np.ndarray
    importance: pd.DataFrame      # rows=feature, cols=fold_i
    test_predictions: pd.DataFrame  # rows=cell line, cols=[y_true, y_pred, fold]

    @property
    def mean_r2(self) -> float:
        return float(np.nanmean(self.fold_r2))

    @property
    def iqr_r2(self) -> float:
        return float(np.nanpercentile(self.fold_r2, 75) - np.nanpercentile(self.fold_r2, 25))


# -----------------------------------------------------------------------------
# Pipeline construction
# -----------------------------------------------------------------------------
def build_pipeline(model_name: str, cfg: ModelingConfig) -> Pipeline:
    """Return a sklearn Pipeline that fits selection + scaling + estimator.

    Composing everything inside Pipeline ensures that ``fit`` only sees the
    training rows of each CV fold, preventing leakage from feature selection
    statistics or scaler means.
    """
    pre = cfg.preprocessing
    steps: list[tuple[str, object]] = [
        ("var_filter", VarianceThreshold(threshold=pre.variance_threshold)),
        ("uni_filter", SelectKBest(score_func=f_regression, k=pre.univariate_k)),
    ]
    if pre.standardize:
        steps.append(("scaler", StandardScaler()))

    if model_name == "elasticnet":
        est = ElasticNetCV(
            l1_ratio=cfg.models.elasticnet.l1_ratio_grid,
            alphas=cfg.models.elasticnet.alpha_grid,
            max_iter=cfg.models.elasticnet.max_iter,
            cv=3,
            random_state=cfg.random_state,
            n_jobs=1,
        )
    elif model_name == "xgboost":
        from xgboost import XGBRegressor

        est = XGBRegressor(
            n_estimators=cfg.models.xgboost.n_estimators,
            max_depth=cfg.models.xgboost.max_depth,
            learning_rate=cfg.models.xgboost.learning_rate,
            subsample=cfg.models.xgboost.subsample,
            colsample_bytree=cfg.models.xgboost.colsample_bytree,
            reg_alpha=cfg.models.xgboost.reg_alpha,
            reg_lambda=cfg.models.xgboost.reg_lambda,
            random_state=cfg.random_state,
            tree_method="hist",
            n_jobs=1,
            verbosity=0,
        )
    else:
        raise ValueError(f"Unknown model_name={model_name!r}")

    steps.append(("model", est))
    return Pipeline(steps)


# -----------------------------------------------------------------------------
# Cross-validation
# -----------------------------------------------------------------------------
def cross_validate_grouped(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    model_name: Literal["elasticnet", "xgboost"],
    cfg: ModelingConfig,
) -> CVResult:
    """Run GroupKFold cross-validation on (X, y) grouped by ``groups``.

    Per fold:
        1. Build a fresh Pipeline.
        2. Fit on the train rows ONLY (the pipeline handles selection +
           standardisation + estimator using only those rows).
        3. Predict on the held-out fold (whose lineages were absent from
           training).
        4. Record R^2, RMSE, Spearman rho, and per-feature importance.

    Returns a ``CVResult`` whose per-fold metrics and importance matrix are
    used downstream for model comparison.
    """
    X = X.copy()
    y = y.astype(float)
    groups = groups.astype("string")

    # Drop rows with NaN target.
    mask = y.notna()
    X = X.loc[mask]
    y = y.loc[mask]
    groups = groups.loc[mask]

    feature_names = X.columns.to_numpy()
    splitter = GroupKFold(n_splits=cfg.cv_splits)

    fold_r2: list[float] = []
    fold_rmse: list[float] = []
    fold_spear: list[float] = []
    importance_per_fold: dict[str, np.ndarray] = {}
    test_records: list[pd.DataFrame] = []

    for fold_idx, (train_idx, test_idx) in enumerate(splitter.split(X, y, groups=groups)):
        Xtr, Xte = X.iloc[train_idx], X.iloc[test_idx]
        ytr, yte = y.iloc[train_idx], y.iloc[test_idx]

        pipe = build_pipeline(model_name, cfg)
        pipe.fit(Xtr.values, ytr.values)
        yhat = pipe.predict(Xte.values)

        fold_r2.append(float(r2_score(yte.values, yhat)))
        fold_rmse.append(float(np.sqrt(mean_squared_error(yte.values, yhat))))
        rho, _ = spearmanr(yte.values, yhat)
        fold_spear.append(float(rho) if np.isfinite(rho) else np.nan)

        # Extract importance using only training-fold-fit statistics.
        importance_per_fold[f"fold_{fold_idx}"] = _extract_importance(
            pipe, feature_names, model_name
        )

        test_records.append(
            pd.DataFrame(
                {
                    "depmap_id": Xte.index,
                    "y_true": yte.values,
                    "y_pred": yhat,
                    "fold": fold_idx,
                }
            )
        )

    importance = pd.DataFrame(importance_per_fold, index=feature_names)
    importance["mean_importance"] = importance.mean(axis=1)
    importance["std_importance"] = importance.std(axis=1)
    importance = importance.sort_values("mean_importance", ascending=False)
    importance.index.name = "feature"
    importance = importance.reset_index()

    test_predictions = pd.concat(test_records, ignore_index=True)
    return CVResult(
        model_name=model_name,
        fold_r2=np.asarray(fold_r2),
        fold_rmse=np.asarray(fold_rmse),
        fold_spearman=np.asarray(fold_spear),
        importance=importance,
        test_predictions=test_predictions,
    )


def _extract_importance(pipe: Pipeline, feature_names: np.ndarray, model_name: str) -> np.ndarray:
    """Return a feature-aligned importance vector for the fitted pipeline.

    Features that the selection step removed receive importance 0 (we never
    leak from full-data importance).
    """
    # Recover which features survived selection.
    var_mask = pipe.named_steps["var_filter"].get_support()
    uni_mask_local = pipe.named_steps["uni_filter"].get_support()
    survived = np.zeros(len(feature_names), dtype=bool)
    survived_indices = np.where(var_mask)[0][uni_mask_local]
    survived[survived_indices] = True

    if model_name == "elasticnet":
        coefs = np.abs(pipe.named_steps["model"].coef_)
    else:
        coefs = pipe.named_steps["model"].feature_importances_

    out = np.zeros(len(feature_names))
    out[survived_indices] = coefs[: survived_indices.size]
    return out


# -----------------------------------------------------------------------------
# Model-vs-model comparison
# -----------------------------------------------------------------------------
def compare_models(
    results_en: CVResult,
    results_xgb: CVResult,
    top_n: int = 25,
) -> dict:
    """Side-by-side comparison along three axes (see module docstring).

    Returns a dict with:
        performance      : DataFrame (model, mean_r2, iqr_r2, mean_rmse, mean_spearman)
        within_stability : DataFrame (model, mean_rank_corr_across_folds)
        between_overlap  : Jaccard of top-N features between the two models
    """
    perf = pd.DataFrame(
        [
            {
                "model": r.model_name,
                "mean_r2": r.mean_r2,
                "iqr_r2": r.iqr_r2,
                "mean_rmse": float(np.nanmean(r.fold_rmse)),
                "mean_spearman": float(np.nanmean(r.fold_spearman)),
            }
            for r in (results_en, results_xgb)
        ]
    )

    within = pd.DataFrame(
        [
            {"model": r.model_name, "mean_rank_corr_across_folds": _within_stability(r, top_n=top_n)}
            for r in (results_en, results_xgb)
        ]
    )

    en_top = set(results_en.importance.head(top_n)["feature"])
    xgb_top = set(results_xgb.importance.head(top_n)["feature"])
    jaccard = (
        len(en_top & xgb_top) / len(en_top | xgb_top) if (en_top | xgb_top) else float("nan")
    )

    return {
        "performance": perf,
        "within_stability": within,
        "between_overlap_jaccard": jaccard,
        "en_top": list(en_top),
        "xgb_top": list(xgb_top),
    }


def _within_stability(result: CVResult, top_n: int) -> float:
    """Mean pairwise Spearman rank correlation of importance across folds."""
    fold_cols = [c for c in result.importance.columns if c.startswith("fold_")]
    if len(fold_cols) < 2:
        return float("nan")
    M = result.importance[fold_cols].fillna(0.0).to_numpy()
    rhos = []
    for i in range(M.shape[1]):
        for j in range(i + 1, M.shape[1]):
            rho, _ = spearmanr(M[:, i], M[:, j])
            if np.isfinite(rho):
                rhos.append(rho)
    return float(np.mean(rhos)) if rhos else float("nan")
