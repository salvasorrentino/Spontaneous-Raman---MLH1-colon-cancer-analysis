from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from Scripts.Figures.fig3_utils import (
    set_style,
    save_figure,
    load_results,
    make_patient_mapping,
    add_patient_labels,
    build_figure,
    build_patient_roc_figure,
    build_fold_stability_figure,
    build_confusion_matrix_figure,
)


# ============================================================
# CONFIG
# ============================================================

MODEL_DIR = Path(
    "saved_models/intra_patient_cv_N15"
)

OUTPUT_DIR = Path(
    "figure3_outputs"
)

PREDICTIONS_PATH = (
    MODEL_DIR
    / "predictions_within_patient_oof.csv"
)

PATIENT_SUMMARY_PATH = (
    MODEL_DIR
    / "summary_by_patient.csv"
)

FOLD_SCORES_PATH = (
    MODEL_DIR
    / "scores_by_patient_fold.csv"
)

BASE_FONTSIZE = 16
FIGSIZE = (15, 9)
DPI = 600

MAKE_SUPPLEMENTARY_ROC = True
MAKE_SUPPLEMENTARY_FOLD_STABILITY = True
MAKE_SUPPLEMENTARY_CONFUSION_MATRIX = True


# ============================================================
# LOAD DATA
# ============================================================

set_style(
    BASE_FONTSIZE
)

predictions, patient_summary, fold_scores = load_results(
    PREDICTIONS_PATH,
    PATIENT_SUMMARY_PATH,
    FOLD_SCORES_PATH,
)

mapping = make_patient_mapping(
    predictions
)

patient_summary_labeled = add_patient_labels(
    patient_summary,
    mapping
)

fold_scores_labeled = add_patient_labels(
    fold_scores,
    mapping
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


print(
    f"Patients included: "
    f"{predictions['origin'].nunique()}"
)

print(
    f"OOF predictions: "
    f"{len(predictions):,}"
)


# ============================================================
# MAIN FIGURE
# ============================================================

fig, roc_data, paired_scores = build_figure(
    predictions,
    patient_summary,
    mapping,
    figsize=FIGSIZE,
)

save_figure(
    fig,
    OUTPUT_DIR,
    "Figure3_within_patient_discrimination",
    dpi=DPI,
)

plt.show()


# ============================================================
# SAVE NUMERICAL OUTPUTS
# ============================================================

mapping.to_csv(
    OUTPUT_DIR
    / "figure3_patient_mapping.csv",
    index=False
)

patient_summary_labeled.to_csv(
    OUTPUT_DIR
    / "figure3_patient_metrics.csv",
    index=False
)

fold_scores_labeled.to_csv(
    OUTPUT_DIR
    / "figure3_fold_metrics.csv",
    index=False
)

paired_scores.to_csv(
    OUTPUT_DIR
    / "figure3_paired_prediction_scores.csv",
    index=False
)

pd.DataFrame({
    "fpr": roc_data["grid"],
    "mean_tpr": roc_data["mean_tpr"],
    "q1_tpr": roc_data["q1_tpr"],
    "q3_tpr": roc_data["q3_tpr"],
}).to_csv(
    OUTPUT_DIR
    / "figure3_macro_roc.csv",
    index=False
)


# ============================================================
# SUPPLEMENTARY 1 — INDIVIDUAL ROC CURVES
# ============================================================

if MAKE_SUPPLEMENTARY_ROC:

    fig_s1 = build_patient_roc_figure(
        predictions,
        mapping,
        ncols=3,
    )

    save_figure(
        fig_s1,
        OUTPUT_DIR,
        "FigureS3_patient_ROC_curves",
        dpi=DPI,
    )

    plt.show()


# ============================================================
# SUPPLEMENTARY 2 — FOLD STABILITY
# ============================================================

if MAKE_SUPPLEMENTARY_FOLD_STABILITY:

    fig_s2 = build_fold_stability_figure(
        fold_scores,
        patient_summary,
        mapping,
    )

    save_figure(
        fig_s2,
        OUTPUT_DIR,
        "FigureS3_fold_level_stability",
        dpi=DPI,
    )

    plt.show()


# ============================================================
# SUPPLEMENTARY 3 — CONFUSION MATRIX
# ============================================================

if MAKE_SUPPLEMENTARY_CONFUSION_MATRIX:

    fig_s3 = build_confusion_matrix_figure(
        predictions
    )

    save_figure(
        fig_s3,
        OUTPUT_DIR,
        "FigureS3_confusion_matrix",
        dpi=DPI,
    )

    plt.show()


# ============================================================
# CONSOLE SUMMARY
# ============================================================

print("\nPatient-level performance:")

print(
    patient_summary_labeled[
        [
            "patient_label",
            "balanced_accuracy",
            "roc_auc",
            "sensitivity_loss",
            "specificity_retained",
        ]
    ].to_string(
        index=False
    )
)


print("\nAcross-patient summary:")

for metric in [
    "balanced_accuracy",
    "roc_auc",
    "sensitivity_loss",
    "specificity_retained",
]:
    x = patient_summary[metric].dropna()

    print(
        f"{metric:24s} "
        f"mean={x.mean():.3f}, "
        f"SD={x.std():.3f}, "
        f"median={x.median():.3f}, "
        f"IQR=[{x.quantile(0.25):.3f}, "
        f"{x.quantile(0.75):.3f}]"
    )


print(
    f"\nMacro-average ROC-AUC: "
    f"{roc_data['macro_auc']:.3f}"
)


# ============================================================
# OUTPUTS
# ============================================================

print("\nSaved outputs:")

print(
    OUTPUT_DIR
    / "Figure3_within_patient_discrimination.png"
)

print(
    OUTPUT_DIR
    / "Figure3_within_patient_discrimination.svg"
)

print(
    OUTPUT_DIR
    / "figure3_patient_metrics.csv"
)

print(
    OUTPUT_DIR
    / "figure3_paired_prediction_scores.csv"
)

print(
    OUTPUT_DIR
    / "figure3_macro_roc.csv"
)

if MAKE_SUPPLEMENTARY_ROC:
    print(
        OUTPUT_DIR
        / "FigureS3_patient_ROC_curves.png"
    )

if MAKE_SUPPLEMENTARY_FOLD_STABILITY:
    print(
        OUTPUT_DIR
        / "FigureS3_fold_level_stability.png"
    )

if MAKE_SUPPLEMENTARY_CONFUSION_MATRIX:
    print(
        OUTPUT_DIR
        / "FigureS3_confusion_matrix.png"
    )