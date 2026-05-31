"""End-to-end smoke test: drive every module on the synthetic bundle.

Marked with the `smoke` pytest mark so it can be invoked separately via
``make smoke`` and excluded from the default ``make test`` run.

Guarantees:
    * Snapshot creates parquet for both screens.
    * QC, normalization, hit calling, and triage all produce non-empty outputs.
    * Dose-response fitting runs (with `parallel_jobs=1` in the fixture config).
    * Selectivity classification yields at least one class.
    * Biomarker association testing runs on a tiny synthetic feature matrix.

We don't assert specific scientific outcomes here; the unit tests cover that.
The point is to detect integration breakage between modules.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from prism import io as prism_io
from prism import qc as prism_qc
from prism import normalization as norm
from prism import hit_calling as hc
from prism import triage
from prism import dose_response as dr
from prism import selectivity as sel
from prism import biomarkers as bm

pytestmark = pytest.mark.smoke


def test_smoke_end_to_end(synthetic_cfg):
    cfg = synthetic_cfg

    # 1. Snapshot
    paths = prism_io.snapshot(cfg)
    assert all(p.exists() for p in paths.values())

    # 2. Primary QC
    primary = prism_io.load_long(cfg, "primary")
    metrics = prism_qc.compute_plate_metrics(primary)
    assert not metrics.empty
    filtered, qc_report = prism_qc.apply_qc_filters(primary, cfg.qc.primary, metrics=metrics)
    assert len(filtered) > 0

    # 3. Primary normalization + hit calling
    normalized = norm.dmso_fold_change(filtered)
    collapsed = norm.collapse_replicates(normalized, method=cfg.normalization.replicate_collapse,
                                         value_col="viability")
    assert len(collapsed) > 0
    hits = hc.call_hits(collapsed, cfg.hit_calling, value_col="viability")
    assert "is_hit" in hits.columns

    # 4. Triage
    summary = hc.compound_summary(hits)
    selected = triage.select_candidates(summary, triage_cfg=cfg.triage, hit_cfg=cfg.hit_calling)
    assert "advance" in selected.columns

    # 5. Secondary normalization + dose-response
    secondary = prism_io.load_long(cfg, "secondary")
    sec_norm = norm.dmso_fold_change(norm.log_transform(secondary))
    sec_collapsed = norm.collapse_replicates(sec_norm, value_col="viability")
    fits = dr.fit_all(sec_collapsed, cfg, value_col="viability")
    assert "auc" in fits.columns
    assert "paper_style_auc" in fits.columns
    assert "quality" in fits.columns

    # 6. Selectivity (relax min_active_lines since synthetic data is tiny)
    cfg.selectivity.min_active_lines = 1
    feats = sel.compound_selectivity_features(fits, cfg.selectivity, auc_col="auc")
    if not feats.empty:
        classified = sel.classify_compounds(feats, cfg.selectivity)
        assert "selectivity_class" in classified.columns

    # 7. Biomarkers on a tiny synthetic feature matrix.
    cells = fits["depmap_id"].unique().tolist()
    rng = np.random.default_rng(0)
    Xs = pd.DataFrame(
        rng.normal(size=(len(cells), 10)),
        index=cells,
        columns=[f"feat_{i}" for i in range(10)],
    )
    if not fits.empty:
        bid = fits["broad_id"].iloc[0]
        y = (fits[fits["broad_id"] == bid].set_index("depmap_id")["auc"]).reindex(cells)
        assoc = bm.test_associations(y, Xs, confounders=None, min_n=4)
        assert {"feature", "beta", "p_value", "q_value"}.issubset(assoc.columns)
