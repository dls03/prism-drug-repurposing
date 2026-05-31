"""Data loading, metadata joining, and parquet snapshotting.

Raw CSVs are wide (cell line rows x well columns), too inconvenient for analysis.
This module converts the raw bundle into a small set of *long-format* parquet
files that every downstream step reads. Conversion is one-time and cached
via a manifest.

The canonical long-format schema is the single source of truth and is enforced
by :func:`validate_long_schema`.

Long-format columns (after :func:`build_long`):
    screen              : "primary" | "secondary"
    column_id           : original well column name in the wide MFI matrix
    plate               : detection or compound plate id (from treatment info)
    well                : well coordinate
    broad_id            : compound identifier
    compound            : compound name (free text; "DMSO" for vehicle)
    dose_uM             : float dose; NaN for controls
    perturbation_type   : "trt_cp" | "vehicle_control" | "positive_control"
    moa                 : nominal mechanism of action (compound-level)
    target              : nominal target (compound-level)
    depmap_id           : cell line id
    ccle_name           : cell line CCLE name
    primary_tissue      : tissue annotation
    pool_id             : screening pool
    mfi                 : raw Luminex median fluorescence intensity (float)

The wide-format CSVs come straight from the Corsello bundle. Column names in
the MFI matrices encode plate/well/screen; we trust treatment_info as the
authoritative parse rather than reparsing the header.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from prism.config import PrismConfig
from prism.utils import (
    Timer,
    ensure_dir,
    file_hash,
    read_manifest,
    resolve_path,
    setup_logging,
    write_manifest,
)

__all__ = [
    "RAW_FILE_MAP",
    "LONG_SCHEMA",
    "load_raw_mfi",
    "load_treatment_info",
    "load_cell_line_info",
    "load_pooling_info",
    "build_long",
    "snapshot",
    "load_long",
    "validate_long_schema",
]


# -----------------------------------------------------------------------------
# Bundle file map. Names match the Corsello bundle exactly.
# -----------------------------------------------------------------------------
RAW_FILE_MAP: dict[str, dict[str, str]] = {
    "primary": {
        "mfi": "primary-screen-primary-mfi.csv",
        "treatment": "primary-screen-replicate-treatment-info.csv",
        "cell_lines": "primary-screen-cell-line-info.csv",
        "pooling": "primary-screen-pooling-info.csv",
    },
    "secondary": {
        "mfi": "secondary-screen-mfi.csv",
        "treatment": "secondary-screen-replicate-treatment-info.csv",
        "cell_lines": "secondary-screen-cell-line-info.csv",
        "pooling": "secondary-screen-pooling-info.csv",
    },
}

# Canonical long-format columns and dtypes. Order is the contract.
LONG_SCHEMA: dict[str, str] = {
    "screen": "category",
    "column_id": "string",
    "plate": "string",
    "well": "string",
    "broad_id": "string",
    "compound": "string",
    "dose_uM": "float64",
    "perturbation_type": "category",
    "moa": "string",
    "target": "string",
    "depmap_id": "string",
    "ccle_name": "string",
    "primary_tissue": "string",
    "pool_id": "string",
    "mfi": "float64",
}


# -----------------------------------------------------------------------------
# Raw loaders. Thin wrappers that resolve paths and apply dtype hints.
# Cell-line-level treatments and pooling files are small; MFI is large.
# -----------------------------------------------------------------------------
def _raw_path(cfg: PrismConfig, screen: str, key: str) -> Path:
    raw_root = resolve_path(cfg.paths.raw, cfg.project_root)
    return raw_root / RAW_FILE_MAP[screen][key]


def load_raw_mfi(
    cfg: PrismConfig,
    screen: Literal["primary", "secondary"],
    cell_line_subset: list[str] | None = None,
) -> pd.DataFrame:
    """Load the wide raw MFI matrix as a pandas DataFrame.

    First column is the cell line identifier (depmap_id). Remaining columns
    are wells. We use pyarrow for read speed and float32 promotion to keep memory
    bounded for the secondary screen (~24M cells).

    If ``cell_line_subset`` is provided, only those rows are returned.
    """
    path = _raw_path(cfg, screen, "mfi")
    # pyarrow engine rejects low_memory; pass it only for the C engine.
    read_kwargs: dict = {}
    if cfg.io.pyarrow_engine:
        read_kwargs["engine"] = "pyarrow"
    else:
        read_kwargs["engine"] = "c"
        read_kwargs["low_memory"] = False
    df = pd.read_csv(path, **read_kwargs)
    # First column is the cell line index; rename for consistency.
    first = df.columns[0]
    df = df.rename(columns={first: "depmap_id"})
    if cell_line_subset is not None:
        df = df[df["depmap_id"].isin(cell_line_subset)].copy()
    return df


def load_treatment_info(
    cfg: PrismConfig,
    screen: Literal["primary", "secondary"],
) -> pd.DataFrame:
    """Load the per-well treatment metadata."""
    path = _raw_path(cfg, screen, "treatment")
    df = pd.read_csv(path, low_memory=False)
    return _normalize_treatment_columns(df, screen=screen)


def load_cell_line_info(
    cfg: PrismConfig,
    screen: Literal["primary", "secondary"],
) -> pd.DataFrame:
    """Load the per-cell-line annotation."""
    path = _raw_path(cfg, screen, "cell_lines")
    df = pd.read_csv(path, low_memory=False)
    keep = [c for c in ["depmap_id", "ccle_name", "primary_tissue", "secondary_tissue"] if c in df.columns]
    return df[keep].drop_duplicates("depmap_id")


def load_pooling_info(
    cfg: PrismConfig,
    screen: Literal["primary", "secondary"],
) -> pd.DataFrame:
    """Load cell line -> pool assignment.

    The Corsello bundle uses ``row_name`` to denote the MFI matrix row label
    (which itself is a depmap_id in this dataset). Primary pooling-info has
    only ``row_name``; secondary has both ``row_name`` and ``depmap_id``.
    We canonicalize to ``depmap_id``.
    """
    path = _raw_path(cfg, screen, "pooling")
    df = pd.read_csv(path, low_memory=False)
    # If the file already has depmap_id, prefer it; otherwise promote row_name.
    if "depmap_id" not in df.columns and "row_name" in df.columns:
        df = df.rename(columns={"row_name": "depmap_id"})
    # Drop redundant row_name once depmap_id exists.
    if "row_name" in df.columns and "depmap_id" in df.columns:
        df = df.drop(columns="row_name")
    keep = [c for c in ["depmap_id", "pool_id", "minipool_id", "detection_pool", "analyte_id"]
            if c in df.columns]
    return df[keep].drop_duplicates("depmap_id")


def _normalize_treatment_columns(df: pd.DataFrame, screen: str) -> pd.DataFrame:
    """Bring the treatment info column names into a consistent canonical set.

    The two screens use slightly different headers. We map both to:
        column_id, plate, well, broad_id, compound, dose_uM,
        perturbation_type, moa, target
    """
    # Treatment info uses different conventions across screens. Apply renames
    # tolerantly: if a target column is missing, leave it absent so downstream
    # validation surfaces the gap.
    candidates = {
        "column_id": ["column_name", "well_id_with_screen", "column_id"],
        "plate": ["detection_plate", "compound_plate", "plate", "plate_id"],
        "well": ["well", "well_id"],
        "broad_id": ["broad_id"],
        "compound": ["name", "compound", "pert_iname"],
        "dose_uM": ["dose", "pert_dose", "pert_dose_uM", "dose_uM"],
        "perturbation_type": ["perturbation_type", "pert_type"],
        "moa": ["moa", "pert_moa"],
        "target": ["target", "gene_target"],
        "clinical_phase": ["phase", "clinical_phase"],
        "disease_area": ["disease.area", "disease_area"],
        "indication": ["indication"],
    }

    rename: dict[str, str] = {}
    for canon, options in candidates.items():
        for opt in options:
            if opt in df.columns and opt != canon:
                rename[opt] = canon
                break

    out = df.rename(columns=rename).copy()

    # The wide MFI matrix's column names are the source of truth for join keys.
    # If treatment info doesn't have a `column_id` column we have to construct it.
    if "column_id" not in out.columns:
        # Fall back to the canonical "PLATE:WELL::SCREEN" pattern.
        plate = out.get("plate")
        well = out.get("well")
        if plate is None or well is None:
            raise ValueError(
                f"treatment_info for screen={screen!r} has no column_id and cannot "
                f"reconstruct one (missing plate or well column)."
            )
        out["column_id"] = plate.astype(str) + ":" + well.astype(str) + "::" + screen.upper()

    # Coerce dose to float; controls have no dose.
    if "dose_uM" in out.columns:
        out["dose_uM"] = pd.to_numeric(out["dose_uM"], errors="coerce")

    # Canonicalise perturbation_type values. The Corsello bundle uses
    # 'experimental_treatment' for compounds; the rest of the framework
    # consistently uses the L1000/CMap convention 'trt_cp'.
    if "perturbation_type" in out.columns:
        pt_map = {
            "experimental_treatment": "trt_cp",
            "trt_cp": "trt_cp",
            "vehicle_control": "vehicle_control",
            "positive_control": "positive_control",
        }
        out["perturbation_type"] = (
            out["perturbation_type"].astype("string").map(pt_map).fillna(out["perturbation_type"])
        )

    # Keep only canonical columns when present (extras stay for debugging).
    canonical = [
        "column_id", "plate", "well", "broad_id", "compound", "dose_uM",
        "perturbation_type", "moa", "target", "clinical_phase",
        "disease_area", "indication",
    ]
    extras = [c for c in out.columns if c not in canonical]
    return out[[c for c in canonical if c in out.columns] + extras]


# -----------------------------------------------------------------------------
# Wide -> long melt + metadata join
# -----------------------------------------------------------------------------
def build_long(
    cfg: PrismConfig,
    screen: Literal["primary", "secondary"],
    log: bool = True,
) -> pd.DataFrame:
    """Construct the canonical long-format DataFrame for one screen.

    Steps:
      1. Load wide MFI, treatment, cell line, and pooling tables.
      2. Apply optional cell-line subsampling for debug runs (config-driven).
      3. Melt wide -> long via ``pd.DataFrame.melt`` on the MFI table.
      4. Left-join treatment, cell line, and pooling metadata.
      5. Coerce types per LONG_SCHEMA, validate, return.
    """
    logger = setup_logging("prism.io")
    if log:
        logger.info("Building long-format for screen=%s", screen)

    treatment = load_treatment_info(cfg, screen)
    cell_lines = load_cell_line_info(cfg, screen)
    pooling = load_pooling_info(cfg, screen)

    # Apply subsampling early so the heavy MFI table is filtered before melting.
    if cfg.io.subsample.enabled:
        rng = np.random.default_rng(cfg.seed)
        cl_ids = cell_lines["depmap_id"].unique()
        if len(cl_ids) > cfg.io.subsample.n_cell_lines:
            cl_keep = rng.choice(cl_ids, size=cfg.io.subsample.n_cell_lines, replace=False)
            cell_lines = cell_lines[cell_lines["depmap_id"].isin(cl_keep)]
        if "broad_id" in treatment.columns:
            cp_ids = treatment["broad_id"].dropna().unique()
            if len(cp_ids) > cfg.io.subsample.n_compounds:
                cp_keep = rng.choice(cp_ids, size=cfg.io.subsample.n_compounds, replace=False)
                # Always keep controls regardless of subsampling.
                ctrl_mask = treatment["perturbation_type"].isin(
                    ["vehicle_control", "positive_control"]
                ) if "perturbation_type" in treatment.columns else pd.Series([False] * len(treatment))
                treatment = treatment[treatment["broad_id"].isin(cp_keep) | ctrl_mask]

    with Timer(f"load_raw_mfi[{screen}]", logger):
        mfi_wide = load_raw_mfi(cfg, screen, cell_line_subset=cell_lines["depmap_id"].tolist())

    # Keep only well columns that survive treatment subsampling.
    valid_cols = set(treatment["column_id"].astype(str))
    well_cols = [c for c in mfi_wide.columns if c != "depmap_id" and c in valid_cols]
    if not well_cols:
        # Subsample may have killed every well; relax to all columns (no subsample).
        well_cols = [c for c in mfi_wide.columns if c != "depmap_id"]

    with Timer(f"melt[{screen}]", logger):
        long_df = mfi_wide.melt(
            id_vars="depmap_id",
            value_vars=well_cols,
            var_name="column_id",
            value_name="mfi",
        )

    # Join treatment metadata (per-well).
    with Timer(f"join treatment[{screen}]", logger):
        long_df = long_df.merge(treatment, on="column_id", how="left", copy=False)

    # Join cell line annotation.
    long_df = long_df.merge(cell_lines, on="depmap_id", how="left", copy=False)

    # Join pooling.
    long_df = long_df.merge(pooling, on="depmap_id", how="left", copy=False)

    # Stamp screen.
    long_df["screen"] = screen

    # Sanity check: did the treatment join actually populate any compound rows?
    # The Corsello SECONDARY treatment-info uses a *logical* column_name
    # ('BRD-XYZ::dose::screen::compound_plate') while the MFI matrix uses
    # *physical* column ids ('detection_plate:well::screen'). Those two
    # spaces do NOT share a join key in the publicly released bundle, so the
    # secondary join can come back empty. Log a clear warning when it does.
    n_with_compound = int(long_df["broad_id"].notna().sum()) if "broad_id" in long_df.columns else 0
    if n_with_compound == 0:
        import logging
        logging.getLogger("prism.io").warning(
            "build_long[%s]: 0 rows matched treatment-info on column_id. "
            "Most likely cause: bundle's %s treatment file uses a different "
            "column-id convention than the MFI matrix (known issue with the "
            "Corsello secondary bundle). Downstream dose-response and "
            "selectivity steps cannot proceed for this screen until a "
            "physical<->logical plate map is supplied.",
            screen, screen,
        )

    # Build/normalize compound name for controls so downstream code doesn't NPE.
    if "compound" in long_df.columns:
        ctrl_mask = long_df["perturbation_type"].eq("vehicle_control") if "perturbation_type" in long_df.columns else None
        if ctrl_mask is not None:
            long_df.loc[ctrl_mask & long_df["compound"].isna(), "compound"] = "DMSO"

    # Ensure all canonical columns exist.
    for col in LONG_SCHEMA:
        if col not in long_df.columns:
            long_df[col] = pd.NA

    # Coerce dtypes & order columns.
    long_df = _coerce_dtypes(long_df, LONG_SCHEMA)
    long_df = long_df[list(LONG_SCHEMA.keys())]
    validate_long_schema(long_df)

    if log:
        logger.info(
            "Long-format built for screen=%s: rows=%d cells=%d compounds=%d",
            screen,
            len(long_df),
            long_df["depmap_id"].nunique(),
            long_df["broad_id"].nunique(),
        )
    return long_df


def _coerce_dtypes(df: pd.DataFrame, schema: dict[str, str]) -> pd.DataFrame:
    for col, dtype in schema.items():
        if col not in df.columns:
            continue
        if dtype == "category":
            df[col] = df[col].astype("category")
        elif dtype == "string":
            df[col] = df[col].astype("string")
        elif dtype == "float64":
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
        else:
            df[col] = df[col].astype(dtype)
    return df


def validate_long_schema(df: pd.DataFrame) -> None:
    """Hard schema check used by every consumer of long-format parquet."""
    missing = [c for c in LONG_SCHEMA if c not in df.columns]
    if missing:
        raise ValueError(f"Long-format DataFrame missing columns: {missing}")
    if df.empty:
        raise ValueError("Long-format DataFrame is empty.")
    if df["mfi"].isna().all():
        raise ValueError("All MFI values are NaN; loader join is likely broken.")


# -----------------------------------------------------------------------------
# Snapshot: raw CSV -> parquet, idempotent via manifest.
# -----------------------------------------------------------------------------
def snapshot(cfg: PrismConfig, force: bool = False) -> dict[str, Path]:
    """Write long-format parquet files for both screens. Idempotent.

    A manifest at ``data/.manifest.json`` records the sha256 of each raw CSV
    plus the package version. If raw inputs and version match a previous run,
    the cached parquet is reused.

    Returns a mapping {screen -> parquet path}.
    """
    logger = setup_logging("prism.io")
    interim = ensure_dir(resolve_path(cfg.paths.interim, cfg.project_root))
    manifest_path = interim.parent / ".manifest.json"
    prev = read_manifest(manifest_path) or {}

    raw_root = resolve_path(cfg.paths.raw, cfg.project_root)
    out_paths: dict[str, Path] = {}
    new_manifest: dict[str, dict] = {"files": {}, "outputs": {}}

    # Hash raw files for cache invalidation.
    for screen, files in RAW_FILE_MAP.items():
        for _key, fname in files.items():
            fpath = raw_root / fname
            if not fpath.exists():
                raise FileNotFoundError(
                    f"Raw file missing: {fpath}. Update configs/default.yaml paths.raw."
                )
            new_manifest["files"][fname] = file_hash(fpath)

    for screen in ("primary", "secondary"):
        out_path = interim / f"{screen}_mfi_long.parquet"
        out_paths[screen] = out_path
        # Decide if we can skip.
        if not force and out_path.exists() and prev.get("outputs", {}).get(screen) == str(out_path):
            prev_files = prev.get("files", {})
            same = all(
                new_manifest["files"].get(f) == prev_files.get(f)
                for f in RAW_FILE_MAP[screen].values()
            )
            if same:
                logger.info("Cache hit for %s; reusing %s", screen, out_path)
                new_manifest["outputs"][screen] = str(out_path)
                continue

        df = build_long(cfg, screen=screen)
        with Timer(f"write parquet[{screen}]", logger):
            table = pa.Table.from_pandas(df, preserve_index=False)
            pq.write_table(table, out_path, compression=cfg.io.parquet_compression)
        logger.info("Wrote %s (%d rows)", out_path, len(df))
        new_manifest["outputs"][screen] = str(out_path)

    write_manifest(manifest_path, new_manifest)
    return out_paths


def load_long(
    cfg: PrismConfig,
    screen: Literal["primary", "secondary"],
    columns: list[str] | None = None,
    filters: list | None = None,
) -> pd.DataFrame:
    """Read a cached long-format parquet. Builds the snapshot on demand.

    ``columns`` and ``filters`` are forwarded to pyarrow for predicate pushdown
    and column pruning.
    """
    interim = resolve_path(cfg.paths.interim, cfg.project_root)
    out_path = interim / f"{screen}_mfi_long.parquet"
    if not out_path.exists():
        snapshot(cfg)
    table = pq.read_table(out_path, columns=columns, filters=filters)
    # The long format is dominated by low-cardinality string columns (cell-line
    # ids, compound ids, plate/well, tissue, moa, ...). On the full primary
    # screen (~9.7M rows) decoding these to ``object`` dtype needs many GB and
    # OOMs on modest machines. Decode them to pandas ``Categorical`` (compact
    # int codes + a small dictionary) instead, and use ``self_destruct`` so each
    # Arrow column is freed as it is converted -- together this cuts peak memory
    # for the primary load from ~several GB to well under 1 GB.
    string_cols = [
        f.name
        for f in table.schema
        if pa.types.is_string(f.type)
        or pa.types.is_large_string(f.type)
        or pa.types.is_dictionary(f.type)
    ]
    df = table.to_pandas(
        categories=string_cols,
        split_blocks=True,
        self_destruct=True,
    )
    del table
    validate_long_schema(df if columns is None else _stub_validate(df))
    return df


def _stub_validate(df: pd.DataFrame) -> pd.DataFrame:
    """When the caller selects a column subset, only validate that the
    subset is non-empty and the join key columns we always expect are present
    or absent intentionally."""
    if df.empty:
        raise ValueError("Long-format read returned an empty frame.")
    return df
