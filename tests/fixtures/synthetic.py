"""Deterministic synthetic-plate generators used by unit and smoke tests.

These mirror the shape of the Corsello bundle (raw wide MFI + treatment +
cell-line + pooling info) at miniature scale so the framework can be exercised
without touching the real data files.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _column_id(plate: str, well: str, screen: str) -> str:
    return f"{plate}:{well}::{screen.upper()}"


def make_bundle(
    out_dir: Path,
    seed: int = 7,
    n_cell_lines: int = 8,
    n_compounds: int = 4,
    n_plates: int = 2,
    wells_per_plate: int = 16,
    doses_secondary: tuple[float, ...] = (0.01, 0.04, 0.16, 0.625, 2.5, 10.0),
) -> dict[str, Path]:
    """Write a self-consistent synthetic raw bundle to ``out_dir``.

    Produces files with names that match RAW_FILE_MAP so the same loaders
    in :mod:`prism.io` can read them.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    cell_lines = pd.DataFrame(
        {
            "depmap_id": [f"ACH-{i:05d}" for i in range(n_cell_lines)],
            "ccle_name": [f"CL_{i}_TISSUE" for i in range(n_cell_lines)],
            "primary_tissue": rng.choice(["lung", "breast", "skin", "blood"], size=n_cell_lines),
            "secondary_tissue": "",
        }
    )

    pooling = pd.DataFrame(
        {
            "depmap_id": cell_lines["depmap_id"],
            "pool_id": rng.choice(["P1", "P2"], size=n_cell_lines),
            "culture_batch": "B1",
        }
    )

    paths: dict[str, Path] = {}

    # ---- PRIMARY (single dose 2.5 uM) ----
    treatments_primary = []
    for p in range(n_plates):
        plate = f"PLATEP{p}"
        # 4 DMSO wells, 2 positive control wells, rest treatment.
        for w_idx in range(wells_per_plate):
            well = f"W{w_idx:02d}"
            col_id = _column_id(plate, well, "primary")
            if w_idx < 4:
                row = dict(column_id=col_id, plate=plate, well=well, broad_id="DMSO",
                           compound="DMSO", dose=np.nan, perturbation_type="vehicle_control",
                           moa="", target="")
            elif w_idx < 6:
                row = dict(column_id=col_id, plate=plate, well=well, broad_id="MG-132",
                           compound="MG-132", dose=2.5, perturbation_type="positive_control",
                           moa="proteasome inhibitor", target="PSMB5")
            else:
                k = (w_idx - 6) % n_compounds
                row = dict(column_id=col_id, plate=plate, well=well, broad_id=f"BRD-{k:04d}",
                           compound=f"compound_{k}", dose=2.5, perturbation_type="trt_cp",
                           moa=f"moa_{k % 2}", target=f"GENE{k}")
            treatments_primary.append(row)
    treatment_primary = pd.DataFrame(treatments_primary)

    # Build wide MFI: rows = cell lines, cols = column_id, values = simulated MFI.
    mfi_primary = _simulate_mfi(rng, treatment_primary, cell_lines)
    mfi_primary.to_csv(out_dir / "primary-screen-primary-mfi.csv", index=False)
    treatment_primary.to_csv(out_dir / "primary-screen-replicate-treatment-info.csv", index=False)
    cell_lines.to_csv(out_dir / "primary-screen-cell-line-info.csv", index=False)
    pooling.to_csv(out_dir / "primary-screen-pooling-info.csv", index=False)
    paths["primary_mfi"] = out_dir / "primary-screen-primary-mfi.csv"
    paths["primary_treatment"] = out_dir / "primary-screen-replicate-treatment-info.csv"

    # ---- SECONDARY (8-point dose-response) ----
    treatments_secondary = []
    for p in range(n_plates):
        plate = f"PLATES{p}"
        # DMSO and pos ctrl wells.
        idx = 0
        for _ in range(4):
            well = f"W{idx:02d}"
            treatments_secondary.append(dict(column_id=_column_id(plate, well, "secondary"),
                                              plate=plate, well=well, broad_id="DMSO",
                                              compound="DMSO", dose=np.nan,
                                              perturbation_type="vehicle_control",
                                              moa="", target=""))
            idx += 1
        for _ in range(2):
            well = f"W{idx:02d}"
            treatments_secondary.append(dict(column_id=_column_id(plate, well, "secondary"),
                                              plate=plate, well=well, broad_id="MG-132",
                                              compound="MG-132", dose=2.5,
                                              perturbation_type="positive_control",
                                              moa="proteasome inhibitor", target="PSMB5"))
            idx += 1
        # Dose-response wells: cycle compounds through doses.
        for k in range(n_compounds):
            for d in doses_secondary:
                well = f"W{idx:02d}"
                treatments_secondary.append(dict(column_id=_column_id(plate, well, "secondary"),
                                                  plate=plate, well=well, broad_id=f"BRD-{k:04d}",
                                                  compound=f"compound_{k}", dose=d,
                                                  perturbation_type="trt_cp",
                                                  moa=f"moa_{k % 2}", target=f"GENE{k}"))
                idx += 1
    treatment_secondary = pd.DataFrame(treatments_secondary)

    mfi_secondary = _simulate_mfi(rng, treatment_secondary, cell_lines)
    mfi_secondary.to_csv(out_dir / "secondary-screen-mfi.csv", index=False)
    treatment_secondary.to_csv(out_dir / "secondary-screen-replicate-treatment-info.csv", index=False)
    cell_lines.to_csv(out_dir / "secondary-screen-cell-line-info.csv", index=False)
    pooling.to_csv(out_dir / "secondary-screen-pooling-info.csv", index=False)
    paths["secondary_mfi"] = out_dir / "secondary-screen-mfi.csv"
    paths["secondary_treatment"] = out_dir / "secondary-screen-replicate-treatment-info.csv"
    return paths


def _simulate_mfi(rng: np.random.Generator, treatment: pd.DataFrame, cell_lines: pd.DataFrame) -> pd.DataFrame:
    """Generate a plausible wide MFI matrix from treatment + cell-line tables.

    DMSO wells get a high baseline; positive controls get a low baseline;
    treatment compounds get baseline scaled by a per-compound, per-cell-line
    sensitivity drawn deterministically from the rng.
    """
    n_cell = len(cell_lines)
    cols = treatment["column_id"].tolist()
    mfi = np.zeros((n_cell, len(cols)), dtype=float)

    baseline = rng.uniform(5000, 9000, size=n_cell)

    # Per-compound x cell-line sensitivity in [0, 1]. 1 means no killing.
    compounds = treatment["broad_id"].unique()
    sens = {c: rng.uniform(0.2, 1.0, size=n_cell) for c in compounds if c not in {"DMSO"}}
    sens["DMSO"] = np.ones(n_cell)

    for j, (_, row) in enumerate(treatment.iterrows()):
        bid = row["broad_id"]
        ptype = row["perturbation_type"]
        s = sens.get(bid, np.ones(n_cell))
        # Positive controls strongly suppress viability.
        if ptype == "positive_control":
            s = np.minimum(s, 0.1)
        noise = rng.normal(loc=1.0, scale=0.05, size=n_cell)
        mfi[:, j] = baseline * s * noise

    out = pd.DataFrame(mfi, columns=cols)
    out.insert(0, "depmap_id", cell_lines["depmap_id"].values)
    return out
