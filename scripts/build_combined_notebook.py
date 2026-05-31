"""Assemble the ten section notebooks into a single ``prism_analysis.ipynb``.

The combined notebook is the report's single source: it imports the ``prism``
package, runs every section in order (snapshot -> primary -> secondary ->
dose-response -> ... -> prioritization), and carries the comprehension quizzes
and the AUC convention note as in-notebook markdown. Render it with stock
nbconvert::

    jupyter nbconvert --to html --execute prism_analysis.ipynb

Section headers are renumbered ``NN`` / ``NN.M``; trailing bare figure
expressions are dropped so each figure renders once under the inline backend's
auto-display (no ``execute_result`` + ``display_data`` duplication).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.report_quizzes import SECTION_QUIZZES

NB_DIR = ROOT / "notebooks"
ORDER = [
    "00_data_snapshot", "01_primary_qc", "02_primary_normalization_hits",
    "03_hit_triage", "04_secondary_qc_norm", "05_dose_response",
    "06_selectivity", "07_biomarkers_modeling", "08_moa", "09_prioritization",
]

# Trailing bare figure expressions to drop (they double-display under the inline
# backend). Table displays like ``metrics`` / ``qc_summary`` are intentionally
# kept.
FIG_VARS = {"fig", "fig_all", "fig_a", "fig_b", "fig_en", "fig_xgb"}

AUC_NOTE = (
    "> **AUC convention.** All internal ranking (selectivity classifier, "
    "biomarker association testing, predictive modeling, repurposing "
    "prioritization) uses the **normalized AUC** column, computed by "
    "log-trapezoidal integration over the dose range that was actually tested. "
    "A second column, `paper_style_auc`, integrates the fitted curve over the "
    "fixed Corsello dose range and is reported alongside for direct "
    "comparability with the published paper; it is **not** used for internal "
    "ranking."
)

# One closing paragraph per analysis section: what we did, the logic behind the
# method, a biological reading, and a bridge to the next section.
SECTION_SUMMARIES = {
    "01_primary_qc": (
        "**Recap and what's next.** We assessed assay quality on the primary screen: "
        "Z'-factor and dynamic range per (plate, cell line), DMSO versus "
        "positive-control separation, and MAD-based well outliers. Cells that fail "
        "are dropped, because a low Z' means the controls overlap and the readout "
        "there is noise rather than biology. Robust MAD rules are used so a few "
        "extreme wells cannot mask themselves. The cells that survive are the ones "
        "where a true cytotoxic effect can be told apart from vehicle. Section 02 "
        "turns these measurements into normalized viabilities and calls hits."
    ),
    "02_primary_normalization_hits": (
        "**Recap and what's next.** We normalized raw MFI to viability with a log "
        "transform and a per-(plate, cell line) DMSO fold-change, then called a hit "
        "wherever viability fell below 0.7. Anchoring to on-plate vehicle wells "
        "removes plate-to-plate drift, so a viability of 0.6 means the same thing "
        "everywhere, and the log turns multiplicative noise into additive noise. A "
        "hit here is a compound that meaningfully inhibits a cell line's growth at "
        "the screened dose. Single-dose hits carry many false positives, so section "
        "03 triages them down to the compounds worth a dose-response follow-up."
    ),
    "03_hit_triage": (
        "**Recap and what's next.** We summarized each compound's primary-hit "
        "behaviour, applied triage criteria to decide which compounds advance, and "
        "checked the shortlist against the compounds the original authors carried "
        "forward. Triage spends the finite secondary-screen capacity on reproducible, "
        "selectively-active compounds rather than pan-toxic or one-off signals. A "
        "compound that kills only a subset of lines is more promising for repurposing "
        "than one that kills everything, which usually just reflects general "
        "toxicity. Section 04 takes the advanced compounds into the secondary screen "
        "and prepares that data for curve fitting."
    ),
    "04_secondary_qc_norm": (
        "**Recap and what's next.** We QC'd and normalized the secondary "
        "dose-response screen with the same plate-anchored strategy as the primary, "
        "collapsed technical replicates with a median, and committed the result for "
        "fitting. We chose the lightweight spike-in plus plate-median normalization "
        "over a heavier batch model such as ComBat, because on-plate DMSO controls "
        "already absorb the dominant plate and pool drift. This keeps the genuine "
        "dose-dependent killing we are about to model while removing technical batch "
        "artefacts. Section 05 fits a dose-response curve to every compound and "
        "cell-line pair and grades the fits."
    ),
    "05_dose_response": (
        "**Recap and what's next.** We fit a 4-parameter logistic to each compound "
        "and cell-line dose-response, summarized fit quality, and saved the reliable "
        "curves with their potency (IC50) and efficacy (AUC) summaries. The 4PL gives "
        "interpretable, bounded parameters, and we rank on a normalized "
        "log-trapezoidal AUC because the doses are geometrically spaced. An activity "
        "pre-screen skips curves that never respond. The AUC captures the whole "
        "dose-response in one number: how potent a compound is and how completely it "
        "kills. Section 06 uses these curves to ask which compounds are selective "
        "rather than broadly toxic."
    ),
    "06_selectivity": (
        "**Recap and what's next.** We computed per-compound selectivity features "
        "from the reliable curves and classified each compound as selective, broadly "
        "cytotoxic, or inactive. Selectivity is scored from the distribution of a "
        "compound's AUCs across cell lines, because a therapeutic window requires "
        "killing some lines while sparing others. A selective compound points to a "
        "context-specific vulnerability, the kind of differential dependency that "
        "makes repurposing plausible. Broad cytotoxicity offers no such window. "
        "Section 07 asks what molecular features of the sensitive cell lines might "
        "explain and predict that selectivity."
    ),
    "07_biomarkers_modeling": (
        "**Recap and what's next.** For the selective compounds we tested whether "
        "cell-line gene expression associates with sensitivity, and trained "
        "predictive models under lineage-aware, leakage-controlled cross-validation. "
        "Group-wise CV and FDR control keep a tissue confound or multiple testing "
        "from looking like a real biomarker. An association links a compound's "
        "selective killing to a candidate molecular handle, a hypothesis for which "
        "patients might respond. Section 08 checks whether those handles line up with "
        "the compound's known mechanism or point to something unexpected."
    ),
    "08_moa": (
        "**Recap and what's next.** We annotated each selective compound's mechanism "
        "by asking whether its biomarker associations point to its nominal target and "
        "pathway or to an unexpected one. A result that lines up with a plausible "
        "mechanism, or coheres around a single novel pathway, is more credible than "
        "scattered noise. An unexpected but coherent mechanism is the repurposing "
        "payoff this step looks for. Section 09 combines selectivity, biomarker "
        "strength, and mechanism confidence into a single ranked shortlist."
    ),
    "09_prioritization": (
        "**Recap.** We combined the evidence from the preceding sections, "
        "selectivity, biomarker support, and mechanism confidence, into one ranked "
        "table of repurposing candidates. We weight several independent lines of "
        "evidence rather than any single metric, because a candidate strong on "
        "multiple axes is less likely to be a fluke of one noisy number. The top of "
        "this list profiles compounds with a context-specific vulnerability, a "
        "molecular handle for patient selection, and a coherent mechanism. The "
        "Limitations note above frames how far these hypothesis-generating results "
        "should be pushed."
    ),
}

TITLE_MD = (
    "# PRISM Drug Repurposing Screen Analysis\n\n"
    "End-to-end analysis of the PRISM primary and secondary (dose-response) "
    "screens: data snapshot, QC, normalization, hit calling, triage, curve "
    "fitting, selectivity, biomarker association, mechanism-of-action, and "
    "repurposing prioritization. Each section closes with a short "
    "*Check your understanding* quiz.\n\n"
    "Run / render with:\n\n"
    "```bash\n"
    "jupyter nbconvert --to html --execute prism_analysis.ipynb\n"
    "```"
)

METADATA_CODE = '''\
# --- Run metadata (reproducibility) -----------------------------------------
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

import subprocess
import prism
from prism.config import load_config
import prism.config as _pc

cfg = load_config()
_cfg_path = _pc._DEFAULT_CONFIG_REL  # relative; absolute paths are not embedded
try:
    _commit = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=str(cfg.project_root), stderr=subprocess.DEVNULL,
    ).decode().strip()
except Exception:
    _commit = "n/a (not a git checkout)"

print("PRISM analysis - run metadata")
print(f"  prism package version : {getattr(prism, '__version__', 'n/a')}")
print(f"  git commit            : {_commit}")
print(f"  config path           : {_cfg_path}")
print(f"  raw data path         : {cfg.paths.raw}")
print(f"  processed data path   : {cfg.paths.processed}")
print(f"  random seed           : {cfg.seed}")
print("  key thresholds")
print(f"    hit viability_threshold        : {cfg.hit_calling.viability_threshold}")
print(f"    secondary min Z'-factor        : {cfg.qc.secondary.min_zprime}")
print(f"    dose-response min_r2           : {cfg.dose_response.min_r2}")
print(f"    dose-response max_nfev / restarts : {cfg.dose_response.max_nfev} / {cfg.dose_response.restarts}")
print(f"    selectivity auc_active_cutoff  : {cfg.selectivity.auc_active_cutoff}")
'''


def renumber_md(src: str, nn: str, counter: list[int]) -> str:
    out = []
    for line in src.splitlines():
        if re.match(r"^#\s+", line) and not line.startswith("##"):
            txt = re.sub(r"^#\s+", "", line)
            txt = re.sub(r"^\s*\d+\s*[-.]\s*", "", txt).strip()
            out.append(f"# {nn}. {txt}")
        elif line.startswith("## "):
            counter[0] += 1
            txt = re.sub(r"^##\s+", "", line)
            txt = re.sub(r"^\s*(Step\s+\d+\s*[-:]\s*|\d+\.\s*)", "", txt, flags=re.I).strip()
            out.append(f"## {nn}.{counter[0]} {txt}")
        else:
            out.append(line)
    return "\n".join(out)


def strip_trailing_fig(src: str) -> str:
    lines = src.rstrip("\n").splitlines()
    while lines and lines[-1].strip() in FIG_VARS:
        lines.pop()
    return "\n".join(lines)


def quiz_md(slug: str, heading: str) -> str | None:
    questions = SECTION_QUIZZES.get(slug)
    if not questions:
        return None
    letters = "ABCD"
    parts = [f"## {heading} Check your understanding\n"]
    for i, q in enumerate(questions, 1):
        parts.append(f"**Q{i}.** {q['q']}\n")
        for j, opt in enumerate(q["options"]):
            parts.append(f"- {letters[j]}. {opt}")
        ans = f"{letters[q['answer']]}. {q['options'][q['answer']]}"
        parts.append(
            f"\n<details><summary>Show answer</summary>\n\n"
            f"**Answer:** {ans}\n\n{q['why']}\n</details>\n"
        )
    return "\n".join(parts)


def build() -> Path:
    cells = [new_markdown_cell(TITLE_MD), new_code_cell(METADATA_CODE)]
    for slug in ORDER:
        nb = nbformat.read(NB_DIR / f"{slug}.ipynb", as_version=4)
        nn = slug[:2]
        counter = [0]
        for c in nb.cells:
            if c.cell_type == "markdown":
                cells.append(new_markdown_cell(renumber_md(c.source, nn, counter)))
            elif c.cell_type == "code":
                cells.append(new_code_cell(strip_trailing_fig(c.source)))
        if slug == "05_dose_response":
            counter[0] += 1
            cells.append(new_markdown_cell(f"## {nn}.{counter[0]} Notes\n\n{AUC_NOTE}"))
        counter[0] += 1
        qmd = quiz_md(slug, f"{nn}.{counter[0]}")
        if qmd:
            cells.append(new_markdown_cell(qmd))
        summary = SECTION_SUMMARIES.get(slug)
        if summary:
            cells.append(new_markdown_cell(summary))

    out = new_notebook(cells=cells)
    out.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    out_path = ROOT / "prism_analysis.ipynb"
    nbformat.write(out, out_path)
    return out_path


if __name__ == "__main__":
    p = build()
    print(f"Wrote {p}")
