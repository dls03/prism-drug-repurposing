"""Biomarker association testing: FDR sanity checks + planted signal recovery."""

from __future__ import annotations

import numpy as np
import pandas as pd

from prism import biomarkers as bm


def test_bh_fdr_monotonic():
    p = pd.Series([0.001, 0.01, 0.02, 0.05, 0.1, 0.5, 0.9])
    q = bm.bh_fdr(p)
    # FDR monotonic in p.
    assert (q.diff().dropna() >= -1e-12).all()
    # Smallest p gives smallest q.
    assert q.iloc[0] < q.iloc[-1]


def test_null_p_values_uniform():
    """Under a true null, p-values should be roughly uniform on [0, 1]."""
    rng = np.random.default_rng(0)
    n = 200
    y = pd.Series(rng.normal(size=n), index=[f"c{i}" for i in range(n)])
    X = pd.DataFrame(
        rng.normal(size=(n, 50)),
        index=y.index,
        columns=[f"feat_{j}" for j in range(50)],
    )
    res = bm.test_associations(y, X, confounders=None, fdr_method="bh", min_n=10)
    # Mean p around 0.5 indicates calibration; q-values should be mostly >= 0.1.
    assert 0.35 <= res["p_value"].mean() <= 0.65
    assert (res["q_value"] < 0.1).mean() < 0.2


def test_planted_signal_recovered():
    """If one feature truly drives y, it should rise to the top by p-value."""
    rng = np.random.default_rng(7)
    n = 200
    cells = [f"c{i}" for i in range(n)]
    feat_true = rng.normal(size=n)
    y = 0.7 * feat_true + rng.normal(scale=0.5, size=n)
    X = pd.DataFrame(rng.normal(size=(n, 49)), index=cells,
                     columns=[f"noise_{j}" for j in range(49)])
    X["true_feat"] = feat_true
    res = bm.test_associations(pd.Series(y, index=cells), X, confounders=None)
    top = res.sort_values("p_value").iloc[0]["feature"]
    assert top == "true_feat"
    assert res.set_index("feature").loc["true_feat", "q_value"] < 0.01


def test_lineage_confounder_removes_spurious_signal():
    """A feature that's purely a lineage indicator should NOT come up as
    significant once lineage is included as a confounder."""
    rng = np.random.default_rng(11)
    n = 200
    cells = [f"c{i}" for i in range(n)]
    lineage = pd.Series(rng.choice(["lung", "breast", "skin"], size=n), index=cells)
    # y depends ENTIRELY on lineage.
    y = pd.Series(lineage.map({"lung": 0.5, "breast": -0.5, "skin": 0.0}).astype(float)
                  + rng.normal(scale=0.1, size=n), index=cells)
    # The "feature" is just an indicator for lung lineage.
    X = pd.DataFrame({"is_lung": (lineage == "lung").astype(float)}, index=cells)
    # With no confounder: feature is highly significant.
    res_no_conf = bm.test_associations(y, X, confounders=None)
    assert res_no_conf.iloc[0]["q_value"] < 0.01
    # With lineage as confounder: signal disappears.
    conf = bm.lineage_dummies(lineage)
    res_conf = bm.test_associations(y, X, confounders=conf)
    assert res_conf.iloc[0]["q_value"] > 0.1
