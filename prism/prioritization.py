"""Repurposing candidate prioritization.

Combine four signals into a composite ranking score:

    selectivity_score        from notebook 06 (compound_selectivity)
    biomarker_strength       max(-log10(q_value)) from notebook 07
    mechanism_confidence     from notebook 08 (moa.mechanism_label)
    clinical_phase_score     mapped from treatment metadata's clinical_phase

Composite = sum(w_i * s_i) with weights from cfg.prioritization.weights.

Outputs a ranked table sorted by composite score, with all individual
components retained for transparency.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from prism.config import PrioritizationConfig

__all__ = [
    "score_clinical_phase",
    "score_biomarker_strength",
    "score_selectivity",
    "score_mechanism",
    "build_ranked_table",
]


def score_clinical_phase(phase: str, mapping: dict[str, float]) -> float:
    if phase is None or (isinstance(phase, float) and np.isnan(phase)):
        return mapping.get("Unknown", 0.1)
    return float(mapping.get(str(phase), mapping.get("Unknown", 0.1)))


def score_biomarker_strength(assoc: pd.DataFrame, q_floor: float = 1e-30) -> float:
    """Convert per-compound association results to a single [0, 1] score."""
    if assoc.empty:
        return 0.0
    min_q = float(assoc["q_value"].min())
    if not np.isfinite(min_q):
        return 0.0
    raw = -np.log10(max(min_q, q_floor))
    return float(min(1.0, raw / 10.0))    # 10 ~= q=1e-10 saturates


def score_selectivity(selectivity_row: pd.Series) -> float:
    """Map selectivity feature panel to a [0, 1] score.

    Heuristic: dip + lineage enrichment + negative skew all push the score up;
    high fraction_killed pushes it down (pan-toxic penalty).
    """
    if selectivity_row is None or selectivity_row.empty:
        return 0.0

    dip_score = float(np.clip(-np.log10(max(selectivity_row.get("dip_p", 1.0), 1e-12)) / 5.0, 0, 1))
    lin_score = float(np.clip(-np.log10(max(selectivity_row.get("lineage_enrichment_p", 1.0), 1e-12)) / 5.0, 0, 1))
    skew_score = float(np.clip(-selectivity_row.get("skew_auc", 0.0), 0, 2) / 2.0)
    frac_killed = float(selectivity_row.get("fraction_killed", 0.0))
    pan_penalty = max(0.0, frac_killed - 0.5) * 2.0  # 0..1
    base = 0.4 * dip_score + 0.3 * lin_score + 0.3 * skew_score
    return float(np.clip(base - 0.5 * pan_penalty, 0.0, 1.0))


def score_mechanism(mechanism: dict) -> float:
    if not mechanism:
        return 0.0
    return float(mechanism.get("confidence", 0.0))


def build_ranked_table(
    selectivity_df: pd.DataFrame,
    associations: pd.DataFrame,
    mechanism_by_compound: dict[str, dict],
    treatment_meta: pd.DataFrame,
    cfg: PrioritizationConfig,
) -> pd.DataFrame:
    """Return a ranked DataFrame of repurposing candidates.

    Inputs:
        selectivity_df       : output of selectivity.classify_compounds (must include broad_id, compound, selectivity_class)
        associations         : long table of per-compound feature associations (broad_id, q_value, ...)
        mechanism_by_compound: {broad_id: mechanism_label(...) dict}
        treatment_meta       : flat compound metadata (broad_id, compound, moa, target, clinical_phase, ...)
        cfg                  : PrioritizationConfig

    Score components and weights are taken from cfg. The output is sorted by
    composite score descending.
    """
    sel = selectivity_df[selectivity_df["selectivity_class"] == "selective"].copy()
    if sel.empty:
        return pd.DataFrame()

    rows = []
    for _, sr in sel.iterrows():
        bid = sr["broad_id"]
        sel_score = score_selectivity(sr)

        comp_assoc = associations[associations["broad_id"] == bid] if "broad_id" in associations.columns else pd.DataFrame()
        bm_score = score_biomarker_strength(comp_assoc)

        mech = mechanism_by_compound.get(bid, {})
        mech_score = score_mechanism(mech)

        tmeta = treatment_meta[treatment_meta["broad_id"] == bid].head(1)
        clinical_phase = tmeta["clinical_phase"].iloc[0] if "clinical_phase" in tmeta.columns and not tmeta.empty else "Unknown"
        cp_score = score_clinical_phase(clinical_phase, cfg.clinical_phase_scores)

        weights = cfg.weights
        composite = (
            weights.selectivity * sel_score
            + weights.biomarker_strength * bm_score
            + weights.mechanism_confidence * mech_score
            + weights.clinical_phase * cp_score
        )

        rows.append(
            {
                "broad_id": bid,
                "compound": sr.get("compound", ""),
                "nominal_moa": tmeta["moa"].iloc[0] if "moa" in tmeta.columns and not tmeta.empty else "",
                "nominal_target": tmeta["target"].iloc[0] if "target" in tmeta.columns and not tmeta.empty else "",
                "clinical_phase": clinical_phase,
                "selectivity_score": sel_score,
                "biomarker_strength_score": bm_score,
                "mechanism_confidence_score": mech_score,
                "mechanism_label": mech.get("label", ""),
                "top_pathway": mech.get("top_pathway", ""),
                "clinical_phase_score": cp_score,
                "composite_score": composite,
            }
        )
    out = pd.DataFrame(rows).sort_values("composite_score", ascending=False).reset_index(drop=True)
    out["rank"] = np.arange(1, len(out) + 1)
    return out
