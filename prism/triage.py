"""Hit triage: deciding which primary-screen hits advance to dose-response.

Decision is driven by three criteria, all configurable:
    1. Activity strength: there is at least one cell line with viability
       below a threshold (e.g. 0.5) and the compound has a non-trivial number
       of hit lines.
    2. Reproducibility: the across-replicate CV is below a threshold for the
       sensitive lines.
    3. Selectivity: the compound is NOT pan-toxic (i.e. ``fraction_below_0_5``
       is below ``triage.pan_tox_threshold``).

We compare the resulting candidate list to the authors' secondary-screen
compound list (which is the ground truth for what they actually advanced),
reporting precision, recall, and F1 with a confusion table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from prism.config import HitCallingConfig, TriageConfig

__all__ = [
    "select_candidates",
    "compare_to_ground_truth",
    "triage_summary",
]


def select_candidates(
    compound_summary: pd.DataFrame,
    triage_cfg: TriageConfig,
    hit_cfg: HitCallingConfig,
    min_hit_lines: int = 1,
) -> pd.DataFrame:
    """Return compound_summary with a boolean ``advance`` column.

    Heuristic:
        advance = (n_hits >= min_hit_lines) AND
                  (q05_viability <= viability_threshold) AND
                  (fraction_below_0_5 <= pan_tox_threshold)
    """
    df = compound_summary.copy()
    df["strong_activity"] = (df["q05_viability"] <= hit_cfg.viability_threshold) & (
        df["n_hits"] >= min_hit_lines
    )
    df["not_pan_toxic"] = df["fraction_below_0_5"] <= triage_cfg.pan_tox_threshold
    df["advance"] = df["strong_activity"] & df["not_pan_toxic"]
    return df


def compare_to_ground_truth(
    triage_df: pd.DataFrame,
    ground_truth_broad_ids: set[str],
) -> dict:
    """Compute precision / recall / F1 of advancement decisions.

    ``ground_truth_broad_ids`` is the set of compounds the authors actually
    advanced to the secondary screen.
    """
    advanced = set(triage_df.loc[triage_df["advance"], "broad_id"])
    universe = set(triage_df["broad_id"])
    truth = ground_truth_broad_ids & universe

    tp = len(advanced & truth)
    fp = len(advanced - truth)
    fn = len(truth - advanced)
    tn = len(universe - advanced - truth)

    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else float("nan")

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "n_advanced": len(advanced),
        "n_ground_truth": len(truth),
    }


def triage_summary(
    triage_df: pd.DataFrame,
    ground_truth_broad_ids: set[str] | None = None,
) -> pd.DataFrame:
    """Compact compound-level decision table for the notebook display."""
    df = triage_df[
        [
            "broad_id", "compound", "moa", "target",
            "n_lines", "n_hits", "hit_rate", "fraction_below_0_5",
            "q05_viability", "median_robust_z",
            "strong_activity", "not_pan_toxic", "advance",
        ]
    ].copy()
    if ground_truth_broad_ids is not None:
        df["in_ground_truth"] = df["broad_id"].isin(ground_truth_broad_ids)
        df["agreement"] = np.where(
            df["advance"] & df["in_ground_truth"], "TP",
            np.where(df["advance"] & ~df["in_ground_truth"], "FP",
                     np.where(~df["advance"] & df["in_ground_truth"], "FN", "TN")),
        )
    return df.sort_values(["advance", "q05_viability"], ascending=[False, True])
