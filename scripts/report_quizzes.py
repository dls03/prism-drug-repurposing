"""Per-section comprehension quizzes for the static HTML report.

Each notebook section in ``prism_report.html`` is followed by a short
multiple-choice quiz (3-4 questions) that checks understanding of the analysis
choices made in that section. Questions are authored against what each notebook
actually does, not generic trivia.

The quiz is rendered as self-contained HTML: each question lists its options and
hides the answer behind a ``<details>`` element, so the report stays a single
static file with no JavaScript required.

``SECTION_QUIZZES`` is keyed by notebook slug (the ``.ipynb`` stem, matching the
section ``id`` used in ``render_report.py``).
"""

from __future__ import annotations

import html
from typing import TypedDict


class Question(TypedDict):
    q: str
    options: list[str]
    answer: int  # zero-based index into options
    why: str


SECTION_QUIZZES: dict[str, list[Question]] = {
    "01_primary_qc": [
        {
            "q": "The Z'-factor is computed per (plate, cell line) cell. What "
                 "does a Z' below the acceptance threshold indicate?",
            "options": [
                "The compound is a confirmed hit",
                "The positive and negative controls do not separate cleanly, so "
                "that cell's measurements are not trustworthy",
                "The plate was read twice",
                "The cell line is resistant to all compounds",
            ],
            "answer": 1,
            "why": "Z' summarises the gap between control means relative to their "
                   "spread; a low Z' means poor dynamic range and unreliable data.",
        },
        {
            "q": "The control-separation figure now draws a box per control with "
                 "faint raw points behind it. Why prefer that over two overlapping "
                 "strip clouds?",
            "options": [
                "Boxes are required by the assay vendor",
                "It hides the outlier wells",
                "Boxes summarise each control's centre and spread so the gap "
                "between DMSO and positive control is readable at a glance",
                "Strip plots cannot show log2(MFI)",
            ],
            "answer": 2,
            "why": "The QC question is about separation of two populations; boxes "
                   "make centre/spread (and therefore the gap) explicit.",
        },
        {
            "q": "Well outliers are flagged with a MAD-based rule rather than a "
                 "standard-deviation rule. Why MAD?",
            "options": [
                "MAD is faster to compute on a GPU",
                "The median absolute deviation is robust to the very outliers it "
                "is trying to flag, unlike the SD",
                "MAD always flags exactly 5% of wells",
                "SD cannot be computed for log-transformed data",
            ],
            "answer": 1,
            "why": "A few extreme wells inflate the SD and mask themselves; the "
                   "median/MAD are resistant to that contamination.",
        },
    ],
    "02_primary_normalization_hits": [
        {
            "q": "Viability is expressed as a fold-change relative to the DMSO "
                 "(vehicle) wells on the same plate. What problem does that solve?",
            "options": [
                "It removes the need for positive controls",
                "It converts raw MFI to a per-plate scale so plate-to-plate signal "
                "differences do not masquerade as biology",
                "It guarantees every compound is a hit",
                "It corrects for cell-line genetics",
            ],
            "answer": 1,
            "why": "Normalising to on-plate vehicle wells puts every plate on a "
                   "comparable 'fraction of untreated' scale.",
        },
        {
            "q": "A hit is called when normalized viability drops below a "
                 "threshold. What is the main risk of setting the threshold too "
                 "loose (too close to 1.0)?",
            "options": [
                "Too few hits to analyse",
                "The dose-response step will run faster",
                "Many noise-driven false positives enter triage and waste the "
                "secondary screen's capacity",
                "The Z'-factor will increase",
            ],
            "answer": 2,
            "why": "A permissive cutoff admits wells that dipped by chance, "
                   "inflating the hit list with false positives.",
        },
        {
            "q": "Why log-transform MFI before normalization?",
            "options": [
                "To make negative values positive",
                "Because barcode abundance is multiplicative/heavy-tailed, and "
                "logs stabilise variance and make fold-changes additive",
                "To reduce the file size",
                "Logs are required for plotting only",
            ],
            "answer": 1,
            "why": "Count-like abundance data is roughly log-normal; the log makes "
                   "spread comparable across scales and ratios into differences.",
        },
    ],
    "03_hit_triage": [
        {
            "q": "Triage narrows the primary hit list before the (expensive) "
                 "secondary dose-response screen. What is the goal?",
            "options": [
                "To maximise the number of compounds carried forward",
                "To keep reproducible, well-behaved hits and drop artefacts, so "
                "secondary capacity is spent on credible leads",
                "To re-run the primary screen",
                "To assign each hit a marketing name",
            ],
            "answer": 1,
            "why": "Triage is a quality gate: spend limited follow-up resources on "
                   "hits most likely to validate.",
        },
        {
            "q": "Why is reproducibility across replicates a useful triage filter?",
            "options": [
                "Replicate agreement is irrelevant to hit quality",
                "Compounds that only score in one replicate are more likely noise "
                "than true actives",
                "It guarantees the compound is non-toxic",
                "It sets the IC50 directly",
            ],
            "answer": 1,
            "why": "A real biological effect repeats; one-off signals are the "
                   "signature of measurement noise.",
        },
        {
            "q": "Pan-active compounds that kill every cell line are often "
                 "down-weighted in triage. Why?",
            "options": [
                "They are too cheap to develop",
                "Indiscriminate toxicity rarely indicates a selective, "
                "repurposable mechanism of interest",
                "They always fail the Z'-factor check",
                "They cannot be fit with a dose-response curve",
            ],
            "answer": 1,
            "why": "Repurposing seeks selective vulnerabilities; a compound toxic "
                   "to everything offers no therapeutic window.",
        },
    ],
    "04_secondary_qc_norm": [
        {
            "q": "Secondary-screen viability is expressed as a per-(plate, cell "
                 "line) fold-change against the DMSO (vehicle) wells. What does "
                 "that normalization buy you?",
            "options": [
                "It removes the need for dose-response fitting",
                "It puts every plate on a comparable 'fraction of untreated' "
                "scale so plate-to-plate signal differences are not mistaken for "
                "drug effect",
                "It guarantees every compound is a hit",
                "It corrects the cell lines' genetics",
            ],
            "answer": 1,
            "why": "Anchoring to on-plate vehicle wells makes viabilities "
                   "comparable across plates and cell lines before curves are fit.",
        },
        {
            "q": "QC runs at the well, cell-line, and batch level (Z'-factor, "
                 "MAD outliers, pool structure) BEFORE normalization. Why gate on "
                 "quality first?",
            "options": [
                "To make the notebook longer",
                "Low-quality wells and plates would otherwise propagate noise into "
                "every downstream curve fit and ranking",
                "Because normalization deletes the raw data",
                "QC has no effect on the results",
            ],
            "answer": 1,
            "why": "Filtering bad measurements up front keeps the dose-response "
                   "fits and selectivity calls from being driven by assay noise.",
        },
        {
            "q": "Technical replicates are collapsed with the MEDIAN rather than "
                 "the mean before curve fitting. Why the median?",
            "options": [
                "The median is faster to compute",
                "It is robust to a single aberrant replicate well, giving a stabler "
                "per-(compound, dose, cell line) value",
                "The mean cannot handle more than two replicates",
                "The median always equals the mean here",
            ],
            "answer": 1,
            "why": "A robust centre keeps one bad replicate from distorting the "
                   "collapsed viability that feeds the fit.",
        },
        {
            "q": "The committed normalization (Strategy A) is spike-in + "
                 "plate-median with DMSO fold-change. If the bundle has no "
                 "spike-in control wells, what happens?",
            "options": [
                "The pipeline aborts with an error",
                "The spike-in step is logged as skipped and normalization proceeds "
                "on the plate-median / DMSO fold-change alone",
                "All viabilities are set to 1.0",
                "Every compound is dropped",
            ],
            "answer": 1,
            "why": "spike_in_normalize logs that no spike-in rows matched and passes "
                   "the data through; the plate-median DMSO anchor still applies.",
        },
    ],
    "05_dose_response": [
        {
            "q": "Curves are fit to (dose, viability) and the report ranks on a "
                 "normalized AUC integrated over the doses actually tested. Why "
                 "also report a separate paper-style AUC?",
            "options": [
                "To double the number of figures",
                "For direct comparability with the published Corsello fixed-dose "
                "AUC, while internal ranking still uses the tested-range metric",
                "Because the normalized AUC is wrong",
                "Paper-style AUC is required to fit the curve",
            ],
            "answer": 1,
            "why": "Two conventions serve two goals: comparability with the paper "
                   "vs an honest integral over the range that was measured.",
        },
        {
            "q": "Only curves meeting reliability criteria are kept as "
                 "'reliable'. What is the danger of ranking on poorly-fit curves?",
            "options": [
                "They render slowly",
                "An unconstrained or barely-sampled fit can yield an extreme "
                "AUC/IC50 that is an artefact, not a real potency",
                "They always overestimate Z'-factor",
                "They cannot be stored in Parquet",
            ],
            "answer": 1,
            "why": "Garbage fits produce confident-looking but meaningless "
                   "potency numbers; filtering protects the ranking.",
        },
        {
            "q": "Why integrate AUC on a log-dose axis (log-trapezoidal) rather "
                 "than a linear-dose axis?",
            "options": [
                "Log axes look nicer",
                "Doses are spaced on a log scale, so log-trapezoidal weights each "
                "tested concentration evenly instead of over-weighting the top dose",
                "Linear integration is impossible in numpy",
                "It removes the need for curve fitting",
            ],
            "answer": 1,
            "why": "With geometric dose spacing, linear integration is dominated "
                   "by the highest concentration; the log axis matches the design.",
        },
    ],
    "06_selectivity": [
        {
            "q": "A compound is labelled selective when it is potent against some "
                 "cell lines but not others. Why is selectivity the key property "
                 "for repurposing?",
            "options": [
                "Selective compounds are cheaper to synthesise",
                "A therapeutic window requires killing target cells while sparing "
                "others; pan-toxic compounds have none",
                "Selectivity guarantees regulatory approval",
                "It is the only property that can be measured",
            ],
            "answer": 1,
            "why": "Differential activity across lineages is what makes a compound "
                   "a candidate against a specific cancer context.",
        },
        {
            "q": "The selectivity classifier ranks on the normalized AUC column. "
                 "Why not rank on raw single-dose viability?",
            "options": [
                "Raw viability is unavailable",
                "AUC integrates the whole dose-response, capturing potency and "
                "efficacy together rather than one arbitrary concentration",
                "Single-dose viability is always zero",
                "AUC is required for plotting",
            ],
            "answer": 1,
            "why": "A one-dose readout is sensitive to where you sampled; AUC "
                   "summarises the entire curve.",
        },
        {
            "q": "What failure mode does a selectivity waterfall plot help you "
                 "spot quickly?",
            "options": [
                "Compounds active everywhere (flat, uniformly low) vs genuinely "
                "selective ones (a few standout sensitive lines)",
                "The exact IC50 of every line",
                "Whether the assay used MFI or luminescence",
                "The cost of the screen",
            ],
            "answer": 0,
            "why": "The waterfall shape distinguishes broad toxicity from the "
                   "spiky profile of true selectivity.",
        },
    ],
    "07_biomarkers_modeling": [
        {
            "q": "Biomarker association tests link a compound's selective activity "
                 "to cell-line features (e.g. mutations, lineage). What is the "
                 "multiple-testing concern here?",
            "options": [
                "Testing many feature-compound pairs inflates false positives "
                "unless p-values are corrected",
                "There is no concern; each test is independent and exact",
                "Tests are too slow to run more than once",
                "Biomarkers cannot be categorical",
            ],
            "answer": 0,
            "why": "Scanning thousands of associations guarantees some spurious "
                   "hits; correction (e.g. FDR) controls that.",
        },
        {
            "q": "A predictive model is trained to predict response from features. "
                 "Why hold out data / cross-validate rather than report training "
                 "fit?",
            "options": [
                "To make training faster",
                "Training-set performance is optimistic; held-out evaluation "
                "estimates how the model generalises to unseen lines",
                "Cross-validation is required to compute AUC",
                "It avoids the need for a biomarker test",
            ],
            "answer": 1,
            "why": "A model can memorise the training data; only out-of-sample "
                   "evaluation reflects real predictive value.",
        },
        {
            "q": "Why prefer an interpretable association/feature-importance view "
                 "over a black-box accuracy number in this context?",
            "options": [
                "Interpretability is legally required",
                "The goal is a testable biological hypothesis (which feature "
                "predicts response), not just a prediction",
                "Black-box models cannot be trained on this data",
                "Accuracy cannot be computed for biomarkers",
            ],
            "answer": 1,
            "why": "Repurposing wants a mechanism-linked, experimentally testable "
                   "biomarker, which needs interpretable associations.",
        },
    ],
    "08_moa": [
        {
            "q": "Mechanism-of-action (MoA) annotations are joined to the "
                 "prioritised compounds. How does MoA strengthen a repurposing "
                 "claim?",
            "options": [
                "It increases the compound's AUC",
                "A plausible, known mechanism that fits the responsive lines makes "
                "the selective activity biologically credible rather than a fluke",
                "It is required to compute selectivity",
                "MoA replaces the need for a secondary screen",
            ],
            "answer": 1,
            "why": "An activity that lines up with a known mechanism and the "
                   "right genetic context is far more convincing than an "
                   "unexplained signal.",
        },
        {
            "q": "Several compounds may share a target or pathway. Why is that "
                 "useful evidence?",
            "options": [
                "It lets you discard all but one compound at random",
                "Concordant activity among compounds hitting the same mechanism "
                "corroborates that the mechanism, not an off-target artefact, "
                "drives the response",
                "It guarantees the compounds are safe",
                "Shared targets make the curves easier to fit",
            ],
            "answer": 1,
            "why": "Mechanistic replication across distinct chemotypes argues "
                   "against a single-compound artefact.",
        },
        {
            "q": "What is a limitation of relying on annotated MoA labels?",
            "options": [
                "They are always complete and correct",
                "Annotations can be missing, partial, or wrong, so absence of a "
                "known MoA is not evidence of no mechanism",
                "They can only be stored as integers",
                "They make the report longer",
            ],
            "answer": 1,
            "why": "MoA databases are incomplete; a blank label means 'unknown', "
                   "not 'mechanism-free'.",
        },
    ],
    "09_prioritization": [
        {
            "q": "The final prioritisation combines selectivity, fit reliability, "
                 "biomarker support and MoA into a ranked list. Why combine "
                 "multiple lines of evidence instead of ranking on AUC alone?",
            "options": [
                "To make the table wider",
                "A candidate strong on several independent axes is more likely to "
                "validate than one that is extreme on a single, possibly noisy, "
                "metric",
                "AUC cannot be sorted",
                "Regulators mandate the exact weighting",
            ],
            "answer": 1,
            "why": "Convergent evidence reduces the chance that a single metric's "
                   "noise drives the top of the list.",
        },
        {
            "q": "All internal ranking uses the normalized (tested-range) AUC, "
                 "stated up front in the report. Why fix and disclose the metric?",
            "options": [
                "To save space",
                "So the ranking is not silently dependent on an unstated metric "
                "choice, and the paper-style AUC remains available for comparison",
                "Because normalized AUC is the only metric that exists",
                "To make the report load faster",
            ],
            "answer": 1,
            "why": "Declaring the ranking metric makes the pipeline auditable and "
                   "prevents accidental metric-shopping.",
        },
        {
            "q": "What is the right way to read the prioritised list for a "
                 "takehome reviewer?",
            "options": [
                "As clinically validated drugs ready for patients",
                "As ranked, hypothesis-generating leads whose evidence and "
                "caveats are traceable through the preceding sections",
                "As a random sample of compounds",
                "As the complete set of all active compounds",
            ],
            "answer": 1,
            "why": "The output is a prioritised hypothesis list with an auditable "
                   "trail, not a clinical conclusion.",
        },
    ],
}


def _render_question(idx: int, q: Question) -> str:
    letters = "ABCD"
    opts = "".join(
        f'<li><span class="qz-letter">{letters[i]}.</span> {html.escape(opt)}</li>'
        for i, opt in enumerate(q["options"])
    )
    correct = f'{letters[q["answer"]]}. {html.escape(q["options"][q["answer"]])}'
    return (
        f'<div class="qz-q">'
        f'<p class="qz-stem"><strong>Q{idx}.</strong> {html.escape(q["q"])}</p>'
        f'<ol class="qz-opts">{opts}</ol>'
        f'<details class="qz-ans"><summary>Show answer</summary>'
        f'<p><strong>Answer:</strong> {correct}</p>'
        f'<p class="qz-why">{html.escape(q["why"])}</p>'
        f'</details></div>'
    )


def render_quiz_html(slug: str, heading: str = "") -> str:
    """Return an HTML fragment with the quiz for ``slug``, or '' if none.

    ``heading`` is an optional section number (e.g. ``"01.6"``) prefixed to the
    quiz title so it slots into the report's ``NN.M`` subsection numbering.
    """
    questions = SECTION_QUIZZES.get(slug)
    if not questions:
        return ""
    body = "".join(_render_question(i + 1, q) for i, q in enumerate(questions))
    prefix = f"{heading} " if heading else ""
    return (
        '<div class="quiz">'
        f"<h3>{prefix}Check your understanding</h3>"
        f"{body}"
        "</div>"
    )


QUIZ_CSS = """
  .quiz { background: #f3f7f4; border: 1px solid #cfe0d4; border-radius: 6px;
          padding: 1em 1.4em; margin: 1.5em 0 0.5em; }
  .quiz h3 { color: #2f6b46; margin-top: 0; }
  .qz-q { margin: 0.8em 0 1.1em; }
  .qz-stem { margin: 0 0 0.4em; }
  .qz-opts { list-style: none; margin: 0 0 0.4em; padding-left: 0.5em; }
  .qz-opts li { margin: 0.15em 0; }
  .qz-letter { font-weight: 600; color: #1f3a5f; margin-right: 0.3em; }
  .qz-ans { margin-left: 0.5em; }
  .qz-ans summary { cursor: pointer; color: #2f6b46; font-weight: 600; }
  .qz-why { color: #444; font-size: 0.92em; margin-top: 0.3em; }
"""
