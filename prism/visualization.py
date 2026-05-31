"""Reusable, theme-controlled plotting factories.

Every function returns a matplotlib ``Figure`` (or list of figures). Saving and
display is the caller's responsibility (the notebook decides where artifacts
go and at what dpi). This keeps the package usable from CLIs and reports
without an interactive backend.

Style follows a compact, publication-friendly default. Override via the
`style` kwarg on each function or globally with ``set_style``.
"""

from __future__ import annotations

from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

__all__ = [
    "set_style",
    "control_separation_strip",
    "zprime_distribution",
    "well_outlier_overview",
    "pool_pca_scatter",
    "viability_histogram",
    "dose_response_panel",
    "selectivity_waterfall",
    "biomarker_volcano",
    "feature_importance_bar",
]


def set_style() -> None:
    """Set a consistent seaborn/matplotlib style for the whole project."""
    sns.set_theme(context="notebook", style="whitegrid", palette="deep")
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )


# Apply on import for notebook convenience.
set_style()


# -----------------------------------------------------------------------------
# QC plots
# -----------------------------------------------------------------------------
def control_separation_strip(
    long_df: pd.DataFrame,
    sample_plates: int | None = 8,
    title: str | None = None,
) -> plt.Figure:
    """Per-plate separation of DMSO vs positive controls in log2(MFI).

    The visual question is whether the two control populations pull apart on
    each plate (the precondition for a trustworthy Z'-factor). To make that
    separation legible we draw a box per control summarising its distribution,
    with the raw wells shown faintly behind it, rather than two overlapping
    point clouds. Controls are relabelled to plain names and the legend is
    placed outside the axes so it never overlaps the data.

    Up to ``sample_plates`` randomly chosen plates are shown to keep the
    figure legible on large screens.
    """
    label_map = {"vehicle_control": "DMSO (vehicle)", "positive_control": "Positive control"}
    palette = {"DMSO (vehicle)": "#4c78a8", "Positive control": "#e45756"}
    hue_order = list(palette)

    df = long_df[long_df["perturbation_type"].isin(label_map)].copy()
    df["Control"] = df["perturbation_type"].map(label_map)
    df["log2_mfi"] = np.log2(df["mfi"].clip(lower=0) + 1.0)

    if sample_plates and df["plate"].nunique() > sample_plates:
        rng = np.random.default_rng(0)
        chosen = rng.choice(df["plate"].unique(), size=sample_plates, replace=False)
        df = df[df["plate"].isin(chosen)]

    order = sorted(df["plate"].unique())
    fig, ax = plt.subplots(figsize=(max(6, len(order) * 0.95), 4.5))
    sns.boxplot(
        data=df, x="plate", y="log2_mfi", hue="Control", order=order,
        hue_order=hue_order, palette=palette, dodge=True, width=0.6,
        fliersize=0, linewidth=1.0, ax=ax,
    )
    # Faint raw wells behind the boxes; suppress the duplicate legend.
    sns.stripplot(
        data=df, x="plate", y="log2_mfi", hue="Control", order=order,
        hue_order=hue_order, palette=palette, dodge=True, jitter=0.18,
        size=2, alpha=0.25, ax=ax, legend=False,
    )
    ax.set_xlabel("Plate")
    ax.set_ylabel("log2(MFI + 1)")
    ax.set_title(title or "Control separation per plate (DMSO vs positive control)")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(title="", loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
    return fig


def zprime_distribution(metrics: pd.DataFrame, threshold: float = 0.0) -> plt.Figure:
    """Histogram of Z'-factor across (plate, cell line) cells.

    Bars are coloured by whether they clear the acceptance threshold (green =
    pass, red = fail), the threshold and median are marked, and the pass/fail
    fractions are annotated, so the figure answers "what share of the screen
    has usable assay quality?" without the reader doing arithmetic.
    """
    z = metrics["zprime"].dropna()
    fig, ax = plt.subplots(figsize=(6.5, 4))

    # Z' is unbounded below: when the control populations overlap it dives to
    # large negative values (down to ~ -1e5 here), which would squash the whole
    # distribution into one spike. Z' < 0 is already "unusable" by definition, so
    # we plot a fixed, interpretable window [-1, 1] and fold the extreme-negative
    # tail into the leftmost bin (its count is preserved, not dropped).
    view_lo, view_hi = -1.0, 1.0
    n_clipped = int((z < view_lo).sum())
    z_view = np.clip(z, view_lo, view_hi)
    bins = np.linspace(view_lo, view_hi, 41)
    _, edges, patches = ax.hist(z_view, bins=bins, edgecolor="white")
    for patch, left in zip(patches, edges[:-1]):
        patch.set_facecolor("#5a9367" if left >= threshold else "#c44e52")

    ax.axvline(threshold, color="black", linestyle="--", linewidth=1.2,
               label=f"min Z' = {threshold:g}")
    if len(z):
        median = float(z.median())
        # Only draw the median line if it falls inside the view window.
        if view_lo <= median <= view_hi:
            ax.axvline(median, color="#1f3a5f", linestyle="-", linewidth=1.2,
                       label=f"median = {median:.2f}")
        else:
            ax.plot([], [], " ", label=f"median = {median:.2f} (off-scale)")
        frac_pass = float((z >= threshold).mean())
        ax.text(0.98, 0.95, f"pass (>= {threshold:g}): {frac_pass * 100:.0f}%",
                transform=ax.transAxes, ha="right", va="top",
                color="#2f6b46", fontsize=9, fontweight="bold")
        ax.text(0.02, 0.95, f"fail: {(1 - frac_pass) * 100:.0f}%",
                transform=ax.transAxes, ha="left", va="top",
                color="#9b2d2d", fontsize=9, fontweight="bold")
        if n_clipped:
            ax.text(0.02, 0.86,
                    f"(incl. {n_clipped} cells with Z' < {view_lo:g}, folded into left bin)",
                    transform=ax.transAxes, ha="left", va="top",
                    color="#9b2d2d", fontsize=7.5)

    ax.set_xlim(view_lo, view_hi)
    ax.set_xlabel("Z'-factor (clipped to [-1, 1])")
    ax.set_ylabel("# (plate, cell line) cells")
    ax.set_title("Z'-factor distribution")
    ax.legend(loc="upper center", fontsize=8)
    return fig


def well_outlier_overview(
    long_df: pd.DataFrame,
    outlier_mask: pd.Series,
    title: str | None = None,
) -> plt.Figure:
    """Per-plate count of flagged outlier wells, split by perturbation type."""
    df = long_df.copy()
    df["outlier"] = outlier_mask.values
    counts = (
        df[df["outlier"]]
        .groupby(["plate", "perturbation_type"], observed=True)
        .size()
        .reset_index(name="n_outliers")
    )
    fig, ax = plt.subplots(figsize=(max(6, counts["plate"].nunique() * 0.6), 4))
    if counts.empty:
        ax.text(0.5, 0.5, "No outliers flagged", ha="center", va="center", transform=ax.transAxes)
    else:
        sns.barplot(data=counts, x="plate", y="n_outliers", hue="perturbation_type", ax=ax)
        ax.tick_params(axis="x", rotation=45)
    ax.set_title(title or "Outlier wells per plate")
    ax.set_ylabel("# flagged wells")
    return fig


def pool_pca_scatter(
    scores: pd.DataFrame,
    explained: np.ndarray,
    color_by: str = "pool_id",
    title: str | None = None,
) -> plt.Figure:
    """PC1 vs PC2 scatter coloured by pool or lineage."""
    fig, ax = plt.subplots(figsize=(6, 5))
    if scores.empty:
        ax.text(0.5, 0.5, "Insufficient data for PCA", ha="center", va="center", transform=ax.transAxes)
        return fig

    sns.scatterplot(data=scores, x="PC1", y="PC2", hue=color_by, ax=ax, s=22, alpha=0.85)
    if len(explained) >= 2:
        ax.set_xlabel(f"PC1 ({explained[0] * 100:.1f}%)")
        ax.set_ylabel(f"PC2 ({explained[1] * 100:.1f}%)")
    ax.set_title(title or f"PCA of DMSO wells coloured by {color_by}")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    return fig


# -----------------------------------------------------------------------------
# Normalization / hit-calling plots
# -----------------------------------------------------------------------------
def viability_histogram(
    viability: pd.Series,
    threshold: float | None = None,
    title: str | None = None,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(viability.dropna(), bins=60, color="#5a9367", edgecolor="white")
    if threshold is not None:
        ax.axvline(threshold, color="crimson", linestyle="--",
                   label=f"hit threshold = {threshold}")
        ax.legend()
    ax.set_xlabel("Viability (treated / DMSO)")
    ax.set_ylabel("# (compound, cell line) pairs")
    ax.set_title(title or "Viability distribution")
    return fig


# -----------------------------------------------------------------------------
# Dose-response panel (used in notebook 05)
# -----------------------------------------------------------------------------
def dose_response_panel(
    fit_records: Iterable[dict],
    ncols: int = 3,
) -> plt.Figure:
    """Plot a grid of dose-response curves from records produced by
    :func:`prism.dose_response.fit_curve`.

    Each record is a dict with keys: ``doses``, ``viability``, ``model_x``,
    ``model_y``, ``compound``, ``cell_line``, ``ic50``, ``auc``, ``r2``.
    """
    records = list(fit_records)
    if not records:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "no fits provided", ha="center")
        return fig
    n = len(records)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.4, nrows * 3.0), squeeze=False)
    for ax, r in zip(axes.flat, records, strict=False):
        ax.scatter(r["doses"], r["viability"], s=14, color="#3a6ea5", alpha=0.8)
        ax.plot(r["model_x"], r["model_y"], color="crimson", lw=1.5)
        ax.set_xscale("log")
        ax.axhline(0.5, color="grey", linestyle=":", lw=0.8)
        ax.set_title(
            f"{r.get('compound', '?')} | {r.get('cell_line', '?')}\n"
            f"IC50={r.get('ic50', float('nan')):.3g} uM  AUC={r.get('auc', float('nan')):.2f}  R^2={r.get('r2', float('nan')):.2f}",
            fontsize=8,
        )
        ax.set_xlabel("Dose (uM)")
        ax.set_ylabel("Viability")
    for ax in axes.flat[len(records):]:
        ax.axis("off")
    fig.tight_layout()
    return fig


# -----------------------------------------------------------------------------
# Downstream plots (selectivity, biomarkers, modeling) - stubs filled later
# -----------------------------------------------------------------------------
def selectivity_waterfall(
    auc_by_compound: pd.DataFrame,
    compound: str,
    threshold: float = 0.7,
) -> plt.Figure:
    """Waterfall plot of AUC across cell lines for one compound."""
    sub = auc_by_compound[auc_by_compound["compound"] == compound].sort_values("auc")
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#c44e52" if v < threshold else "#a0a0a0" for v in sub["auc"]]
    ax.bar(range(len(sub)), sub["auc"], color=colors, edgecolor="none")
    ax.axhline(threshold, color="black", linestyle="--", lw=0.8)
    ax.set_xlabel("Cell lines (sorted)")
    ax.set_ylabel("AUC")
    ax.set_title(f"Selectivity waterfall: {compound}")
    return fig


def biomarker_volcano(
    assoc: pd.DataFrame,
    label_top: int = 10,
    title: str | None = None,
) -> plt.Figure:
    """Beta vs -log10(q) volcano for biomarker associations."""
    fig, ax = plt.subplots(figsize=(6, 5))
    x = assoc["beta"]
    y = -np.log10(assoc["q_value"].clip(lower=1e-300))
    ax.scatter(x, y, s=8, color="#3a6ea5", alpha=0.5)
    if "feature" in assoc.columns:
        top = assoc.sort_values("q_value").head(label_top)
        for _, row in top.iterrows():
            ax.annotate(str(row["feature"]),
                        (row["beta"], -np.log10(max(row["q_value"], 1e-300))),
                        fontsize=7, alpha=0.85)
    ax.axhline(-np.log10(0.1), color="crimson", linestyle="--", lw=0.8)
    ax.set_xlabel("Effect size (beta)")
    ax.set_ylabel(r"$-\log_{10}$ q-value")
    ax.set_title(title or "Biomarker associations")
    return fig


def feature_importance_bar(importance: pd.DataFrame, top_n: int = 20) -> plt.Figure:
    """Mean importance bar chart with per-fold spread as error bars."""
    sub = importance.sort_values("mean_importance", ascending=False).head(top_n)
    fig, ax = plt.subplots(figsize=(6, max(3, top_n * 0.25)))
    y = np.arange(len(sub))
    ax.barh(y, sub["mean_importance"], xerr=sub.get("std_importance"),
            color="#5a9367", edgecolor="none")
    ax.set_yticks(y)
    ax.set_yticklabels(sub["feature"])
    ax.invert_yaxis()
    ax.set_xlabel("Mean importance")
    ax.set_title("Top features (mean +/- sd across CV folds)")
    return fig
