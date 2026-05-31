"""Mechanism of action interrogation.

For each selective compound we ask whether the biomarker associations point
to the *nominal* drug target (the canonical pathway in the treatment_info
metadata) or to a different mechanism.

We provide three lightweight tools:

1. ``target_lookup``           : returns the nominal target gene(s) for a compound.
2. ``on_target_evidence``      : does the nominal target gene appear in the
                                  top biomarker hits (above a q cutoff)?
3. ``pathway_enrichment``      : hypergeometric test over a small bundled
                                  gene-set catalog. The catalog is intentionally
                                  small and editable; the function accepts an
                                  external catalog for production use.

The ``mechanism_label`` integrates all three signals:
    on_target           : nominal target gene is itself a top hit
    pathway_consistent  : nominal pathway is enriched (but the target gene is not)
    novel_hypothesis    : a different gene/pathway dominates the hits
    weak_evidence       : no significant hits at the configured FDR
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from prism.config import MOAConfig

__all__ = [
    "target_lookup",
    "on_target_evidence",
    "pathway_enrichment",
    "build_default_gene_sets",
    "mechanism_label",
]


# -----------------------------------------------------------------------------
# Target lookup
# -----------------------------------------------------------------------------
def target_lookup(treatment_info: pd.DataFrame, broad_id: str) -> tuple[list[str], str]:
    """Return (target genes, MOA string) for a compound from treatment info.

    The Corsello bundle uses semicolon- or comma-separated target lists.
    """
    sub = treatment_info[treatment_info["broad_id"] == broad_id].head(1)
    if sub.empty:
        return [], ""
    target = sub["target"].fillna("").iloc[0]
    moa = sub["moa"].fillna("").iloc[0] if "moa" in sub.columns else ""
    genes = [g.strip() for g in str(target).replace(",", ";").split(";") if g.strip()]
    return genes, str(moa)


# -----------------------------------------------------------------------------
# On-target check
# -----------------------------------------------------------------------------
def on_target_evidence(
    assoc: pd.DataFrame,
    nominal_genes: list[str],
    q_cutoff: float,
) -> dict:
    """Is any nominal target gene among the significant biomarker hits?

    Match is performed on the feature name; features such as 'EGFR (1956)'
    from CCLE expression are matched by stripping the parenthesised id.
    """
    if assoc.empty or not nominal_genes:
        return {"on_target_genes": [], "min_q": float("nan"), "is_on_target": False}

    def _normalise(name: str) -> str:
        return str(name).split(" (")[0].strip().upper()

    feat_norm = assoc["feature"].astype(str).map(_normalise)
    targets = {g.upper() for g in nominal_genes}
    sig = assoc[(assoc["q_value"] < q_cutoff) & feat_norm.isin(targets)]
    return {
        "on_target_genes": sorted(set(feat_norm[feat_norm.isin(targets)].tolist())),
        "min_q": float(sig["q_value"].min()) if not sig.empty else float("nan"),
        "is_on_target": not sig.empty,
    }


# -----------------------------------------------------------------------------
# Pathway enrichment (hypergeometric over a gene-set catalog)
# -----------------------------------------------------------------------------
def pathway_enrichment(
    assoc: pd.DataFrame,
    gene_sets: dict[str, set[str]],
    q_cutoff: float,
    cfg: MOAConfig,
) -> pd.DataFrame:
    """Hypergeometric enrichment of top biomarker hits in each gene set.

    Returns a DataFrame with columns:
        gene_set, k, K, n, N, p_value, q_value
    where (using the standard hypergeometric notation)
        k = significant hits in the gene set
        K = total significant hits
        n = total features that belong to the gene set (background)
        N = total features tested
    """
    if assoc.empty:
        return pd.DataFrame(columns=["gene_set", "k", "K", "n", "N", "p_value", "q_value"])

    def _normalise(name: str) -> str:
        return str(name).split(" (")[0].strip().upper()

    feat_norm = assoc["feature"].astype(str).map(_normalise)
    N = int(len(feat_norm))
    sig_mask = assoc["q_value"] < q_cutoff
    K = int(sig_mask.sum())
    sig_genes = set(feat_norm[sig_mask])

    rows = []
    for name, genes in gene_sets.items():
        if len(genes) < cfg.min_gene_set_size or len(genes) > cfg.max_gene_set_size:
            continue
        genes_u = {g.upper() for g in genes}
        in_set = feat_norm.isin(genes_u)
        n = int(in_set.sum())
        if n == 0:
            continue
        k = int(in_set[sig_mask].sum())
        # Survival function gives P(X >= k) for hypergeometric.
        p = stats.hypergeom.sf(k - 1, N, n, K) if K > 0 else float("nan")
        rows.append({"gene_set": name, "k": k, "K": K, "n": n, "N": N, "p_value": p})
    out = pd.DataFrame(rows)
    if not out.empty:
        _, q, _, _ = multipletests(out["p_value"].fillna(1.0).values, method="fdr_bh")
        out["q_value"] = q
        out = out.sort_values("q_value")
    return out


# -----------------------------------------------------------------------------
# Tiny built-in gene-set catalog (proof of concept, editable)
# -----------------------------------------------------------------------------
def build_default_gene_sets() -> dict[str, set[str]]:
    """A minimal, hand-curated gene-set catalog used when no external pathway
    file is provided. In production, replace with KEGG/Reactome/MSigDB.

    The sets focus on pathways that recur in PRISM biomarker discovery so the
    framework can demonstrate the enrichment step on toy or partial data.
    """
    return {
        "MAPK_signaling": {"BRAF", "MAP2K1", "MAPK1", "MAPK3", "RAF1", "KRAS", "NRAS", "HRAS"},
        "PI3K_AKT_mTOR": {"PIK3CA", "PIK3CB", "PIK3CD", "AKT1", "AKT2", "AKT3", "MTOR", "PTEN", "TSC1", "TSC2"},
        "DNA_damage_response": {"TP53", "ATM", "ATR", "BRCA1", "BRCA2", "CHEK1", "CHEK2", "PARP1", "PARP2"},
        "Cell_cycle": {"CDK1", "CDK2", "CDK4", "CDK6", "CCND1", "CCNE1", "RB1", "E2F1"},
        "Apoptosis": {"BCL2", "BCL2L1", "MCL1", "BAX", "BAK1", "CASP3", "CASP9"},
        "Proteasome": {"PSMB5", "PSMB1", "PSMB2", "PSMA1", "PSMA2"},
        "Metallothioneins": {"MT1A", "MT1B", "MT1E", "MT1F", "MT1G", "MT1H", "MT1X", "MT2A"},
        "RTK_signaling": {"EGFR", "ERBB2", "ERBB3", "ERBB4", "MET", "FGFR1", "FGFR2", "FGFR3", "FGFR4"},
        "Notch_signaling": {"NOTCH1", "NOTCH2", "NOTCH3", "DLL1", "JAG1", "JAG2"},
        "WNT_signaling": {"CTNNB1", "APC", "AXIN1", "AXIN2", "GSK3B", "WNT3A"},
    }


# -----------------------------------------------------------------------------
# Integrated mechanism label
# -----------------------------------------------------------------------------
def mechanism_label(
    on_target: dict,
    pathway_df: pd.DataFrame,
    nominal_moa: str,
    pathway_q_cutoff: float,
) -> dict:
    """Combine on-target evidence + pathway enrichment into a single label.

    Returns:
        {
            "label"          : on_target | pathway_consistent | novel_hypothesis | weak_evidence
            "evidence"       : short human-readable string
            "top_pathway"    : pathway with smallest q-value (or "")
            "confidence"     : numeric score in [0, 1]
        }
    """
    if on_target.get("is_on_target"):
        return {
            "label": "on_target",
            "evidence": f"nominal target gene(s) significant: {on_target['on_target_genes']}",
            "top_pathway": "",
            "confidence": 0.9,
        }

    if pathway_df.empty:
        return {
            "label": "weak_evidence",
            "evidence": "no significant pathway enrichment found",
            "top_pathway": "",
            "confidence": 0.1,
        }

    top = pathway_df.iloc[0]
    if top["q_value"] < pathway_q_cutoff:
        # Heuristic: if the top pathway name appears in the nominal MOA, call it consistent.
        name_l = str(top["gene_set"]).lower()
        moa_l = str(nominal_moa).lower()
        if any(token in moa_l for token in name_l.replace("_", " ").split()):
            return {
                "label": "pathway_consistent",
                "evidence": f"pathway {top['gene_set']} enriched (q={top['q_value']:.2g}); consistent with nominal MOA {nominal_moa!r}",
                "top_pathway": top["gene_set"],
                "confidence": 0.7,
            }
        return {
            "label": "novel_hypothesis",
            "evidence": f"pathway {top['gene_set']} enriched (q={top['q_value']:.2g}) but NOT in nominal MOA {nominal_moa!r}",
            "top_pathway": top["gene_set"],
            "confidence": 0.6,
        }

    return {
        "label": "weak_evidence",
        "evidence": "no pathway passes FDR cutoff",
        "top_pathway": "",
        "confidence": 0.2,
    }
