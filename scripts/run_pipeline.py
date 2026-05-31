"""Headless end-to-end pipeline runner.

Executes the canonical sequence of analysis steps WITHOUT going through
Jupyter. Useful for CI smoke runs and for the production-style entry point
documented in the README.

For the full narrative + figures + MCQs, use ``scripts/render_report.py``
which executes the notebooks instead.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from prism import set_seeds, setup_logging
from prism.config import load_config
from prism import io as prism_io
from prism import qc as prism_qc
from prism import normalization as norm
from prism import hit_calling as hc
from prism import triage
from prism import dose_response as dr
from prism import selectivity as sel
from prism.utils import Timer, ensure_dir, resolve_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(override_path=args.config)
    set_seeds(cfg.seed)
    log = setup_logging("pipeline")
    processed = ensure_dir(resolve_path(cfg.paths.processed, cfg.project_root))

    with Timer("snapshot", log):
        prism_io.snapshot(cfg)

    with Timer("primary_qc + normalization + hits", log):
        primary = prism_io.load_long(cfg, "primary")
        metrics = prism_qc.compute_plate_metrics(primary)
        filtered, _ = prism_qc.apply_qc_filters(primary, cfg.qc.primary, metrics=metrics)
        normalized = norm.dmso_fold_change(norm.log_transform(filtered, pseudocount=cfg.io.pseudocount))
        collapsed = norm.collapse_replicates(normalized, method=cfg.normalization.replicate_collapse,
                                             value_col="viability")
        hits = hc.call_hits(collapsed, cfg.hit_calling, value_col="viability")
        hits.to_parquet(processed / "primary_hits.parquet",
                        compression=cfg.io.parquet_compression, index=False)

    with Timer("hit triage", log):
        summary = hc.compound_summary(hits)
        secondary_treatment = prism_io.load_treatment_info(cfg, "secondary")
        # Secondary treatment-info may or may not have perturbation_type;
        # in the Corsello bundle it lists treatment compounds only.
        if "perturbation_type" in secondary_treatment.columns:
            ground_truth = set(secondary_treatment.loc[
                secondary_treatment["perturbation_type"] == "trt_cp", "broad_id"
            ].dropna().astype(str))
        else:
            ground_truth = set(secondary_treatment["broad_id"].dropna().astype(str))
        selected = triage.select_candidates(summary, triage_cfg=cfg.triage, hit_cfg=cfg.hit_calling)
        gt_metrics = triage.compare_to_ground_truth(selected, ground_truth)
        log.info("triage vs ground truth: %s", gt_metrics)
        triage.triage_summary(selected, ground_truth).to_csv(
            processed / "triage_decisions.csv", index=False)

    with Timer("secondary qc + norm", log):
        secondary = prism_io.load_long(cfg, "secondary")
        n_trt = int((secondary["perturbation_type"] == "trt_cp").sum())
        if n_trt == 0:
            log.warning(
                "Secondary screen has no treatment-annotated wells (known plate-map "
                "gap in the public Corsello bundle; see README). Skipping "
                "dose-response, selectivity, biomarker, MOA, and prioritization steps."
            )
            log.info("Pipeline complete (primary chain only).")
            return 0
        sec_norm = norm.normalize_secondary(secondary, cfg, strategy="spike_in_combat")
        sec_norm.to_parquet(processed / "secondary_collapsed.parquet",
                            compression=cfg.io.parquet_compression, index=False)

    with Timer("dose-response fits", log):
        fits = dr.fit_all(sec_norm, cfg, value_col="viability")
        reliable = fits[fits["quality"].isin(["reliable", "extrapolated_ic50"])].copy()
        reliable.drop(columns=["doses", "viability"], errors="ignore").to_parquet(
            processed / "dose_response_reliable.parquet",
            compression=cfg.io.parquet_compression, index=False)

    with Timer("selectivity classification", log):
        feats = sel.compound_selectivity_features(reliable, cfg.selectivity, auc_col="auc", seed=cfg.seed)
        if not feats.empty:
            classified = sel.classify_compounds(feats, cfg.selectivity)
            classified.to_parquet(processed / "compound_selectivity.parquet",
                                  compression=cfg.io.parquet_compression, index=False)
            log.info("selectivity class counts: %s",
                     classified["selectivity_class"].value_counts().to_dict())

    log.info("Pipeline complete. For biomarkers + MOA + prioritization, run scripts/render_report.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
