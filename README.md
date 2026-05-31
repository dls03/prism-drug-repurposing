# PRISM Drug Repurposing Screen Analysis

A reproducible, modular analysis framework for the **PRISM Repurposing screen**
data from Corsello et al., 2020 (*Nature Cancer*). Built as if it were an
internal computational biology platform: the core logic lives in an importable
Python package, notebooks are thin orchestration layers, and every threshold
is driven by config.

## What this framework does

End-to-end, raw plate-level MFI to repurposing candidate ranking:

1. **Primary screen QC** at well, cell line, and batch level
2. **Normalization & hit calling** (log transform, DMSO fold-change, robust z)
3. **Hit triage** for dose-response follow-up, with ground-truth comparison
4. **Secondary screen QC, normalization, batch correction** (spike-in only vs ComBat, compared)
5. **Dose-response curve fitting** (4PL Hill, multistart, parallel)
6. **Selective vs broad cytotoxicity** classification
7. **Biomarker discovery + predictive modeling** (ElasticNet + XGBoost under lineage-aware GroupKFold)
8. **Mechanism of action interrogation** vs nominal target
9. **Repurposing candidate prioritization**

Each step ships with a multiple choice question in the corresponding notebook
that captures the main scientific insight from the analysis.

## Repository layout

```
prism_analysis/
├── data/               raw (untouched), interim (parquet snapshots), processed
├── prism/              core importable package - all analysis logic lives here
├── notebooks/          thin orchestration + narrative + MCQs
├── configs/            yaml configs; every threshold has a config key
├── outputs/            figures, tables, final HTML report
├── tests/              unit tests + end-to-end smoke pipeline
├── scripts/            CLI entry points (snapshot, pipeline, report)
├── pyproject.toml
├── requirements.txt
├── Makefile
└── README.md
```

## Quickstart

```bash
# 1. Install in editable mode with dev extras
make install

# 2. Point configs/default.yaml at the raw data bundle, then snapshot to parquet
make snapshot

# 3. Run unit tests
make test

# 4. Run the end-to-end synthetic-data smoke test
make smoke

# 5. Execute all notebooks and render the static HTML report
make report
```

## Configuration

All thresholds live in `configs/default.yaml`. To override for fast iteration:

```bash
PRISM_CONFIG=configs/debug.yaml make pipeline
```

Modules never hardcode numeric thresholds. Search the repo for a magic number
and it should be in a config file.

## Design principles

- **Notebooks are thin.** They import from `prism`, call functions, and render
  plots. Notebooks contain no analysis logic and no hidden state.
- **Parquet as the contract.** Every step reads parquet and writes parquet.
  Any step is independently re-runnable.
- **Determinism.** `prism.utils.set_seeds(cfg.seed)` is called at the start of
  every entrypoint. Joblib parallel paths derive per-task seeds from a single
  `SeedSequence` so output is bit-identical across runs.
- **No leakage.** Step 7 fits feature selection and standardization inside
  each training fold of `GroupKFold(by lineage)`. The contract is enforced in
  `prism.modeling.cross_validate_grouped` and stated verbatim in the notebook.

## Scientific defaults

The framework defaults to choices that are well-justified for screening data
(documented inline in `configs/default.yaml`):

- Log2(MFI + 1) transformation before normalization
- Plate-wise DMSO median for fold-change normalization
- Robust z-score for hit calling, with viability threshold as orthogonal gate
- 4-parameter logistic dose-response with multistart and parameter bounds
- ComBat batch correction with biological covariates preserved, compared head-to-head against spike-in-only
- Benjamini-Hochberg FDR control for biomarker association testing
- Lineage as the grouping key in cross-validation to prevent tissue leakage

### AUC conventions

Two AUC values are computed per fitted curve:

| Column | Definition | Use |
|---|---|---|
| `auc` (normalized) | Log-trapezoidal integration of observed viability over the *actual tested* dose range, normalized by the range width. | **PRIMARY** metric for all internal ranking: selectivity, biomarkers, modeling, prioritization. |
| `paper_style_auc` | Log-trapezoidal integration of the *fitted* 4PL curve over a fixed Corsello dose range. | External comparability against the published paper. **Never used** for internal ranking. |

This split is deliberate: normalized AUC is more robust within this screen
because it stays close to the data, while paper-style AUC depends on curve
extrapolation outside the tested range and exists only to compare against
published numbers. The report makes this distinction explicit at every step
that reports AUC.

### Bundle correctness note: secondary treatment-info file

The `corsello_prism_txbench/` bundle as initially shipped had a
**misnamed file**: the file called `secondary-screen-replicate-treatment-info.csv`
was actually the *collapsed* per-condition file (3.79 MB, ~13K rows of
logical condition ids like `broad_id::dose::screen_id::compound_plate`).
The proper *replicate*-level file (15.69 MB, ~49K rows of physical well
ids like `detection_plate:well::screen_id`) is the one needed to join
against the MFI matrix.

The proper file was retrieved from the Figshare release
[10.6084/m9.figshare.9393293](https://doi.org/10.6084/m9.figshare.9393293)
(file id 20237760). The bundle now contains both:

| File | Purpose | Source |
|---|---|---|
| `secondary-screen-replicate-treatment-info.csv` (15.69 MB) | Replicate-level: one row per physical well, joins to MFI | Re-downloaded from Figshare |
| `secondary-screen-replicate-collapsed-treatment-info.csv` (3.79 MB) | Per-condition: one row per (compound, dose, screen, plate); useful for compound-level metadata | Originally shipped under wrong name |

`prism.io.build_long` joins the replicate-level file against the MFI on
the physical `column_id`; the per-row `perturbation_type` then drives
DMSO/positive-control identification.

If `build_long[secondary]` ever reports `0 compounds` again, the most
likely cause is that the wrong file is in place. A loud WARNING is
emitted so the failure cannot be silently downstream-amplified.

### Optional dependencies and fallback logging

- `inmoose` provides parametric ComBat. If unavailable, the framework falls
  back to a simple per-batch location-scale adjustment. This fallback is
  always logged at WARNING level and surfaced in the report so results are
  never silently model-dependent.
- The spike-in barcode identifier convention is configurable via
  `normalization.spike_in.identifier_keyword`. If no spike-in rows match,
  spike-in normalization is skipped with an explicit WARNING.

## Citation

Corsello, S.M., Nagari, R.T., Spangler, R.D., et al. **Discovering the
anti-cancer potential of non-oncology drugs by systematic viability profiling.**
*Nature Cancer* 1, 235-248 (2020). https://doi.org/10.1038/s43018-019-0018-6
