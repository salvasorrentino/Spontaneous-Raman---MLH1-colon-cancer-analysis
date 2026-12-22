from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score

from Scripts.Figures.fig4_utils import (
    set_style,
    save_figure,
    load_results,
    make_patient_mapping,
    aggregate_shap,
    calculate_grouped_shap_statistics,
    make_class_contrast_table,
    build_figure,
    build_confusion_matrix_figure,
    build_grouped_patient_heatmap,
    build_grouped_dependence_figure,
    build_class_contrast_figure,
    build_grouped_spectral_map,
)


# ============================================================
# CONFIG
# ============================================================

MODEL_DIR = Path(
    "saved_models/lopo_patient_out_N15"
)

OUTPUT_DIR = Path(
    "./figure4_outputs"
)

BASE_FONTSIZE = 16
FIGSIZE = (15, 9)
DPI = 600

# +/- 5 cm-1
SHAP_GROUP_TOLERANCE = 5.0

SHAP_TOP_N_MAIN = 8
SHAP_TOP_N_HEATMAP = 8
SHAP_TOP_N_DEPENDENCE = 6
SHAP_TOP_N_CLASS = 10

MAKE_SUPP_CONFUSION = True
MAKE_SUPP_HEATMAP = True
MAKE_SUPP_DEPENDENCE = True
MAKE_SUPP_CLASS_CONTRAST = True
MAKE_SUPP_SPECTRAL_MAP = True


# ============================================================
# LOAD
# ============================================================

set_style(BASE_FONTSIZE)

predictions, scores, raw_shap = load_results(
    MODEL_DIR
)

mapping = make_patient_mapping(
    predictions
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# GROUP SHAP
# ============================================================

grouped = aggregate_shap(
    raw_shap,
    tolerance=SHAP_GROUP_TOLERANCE
)

(
    global_stats,
    patient_delta,
    patient_class
) = calculate_grouped_shap_statistics(
    grouped
)

class_contrast = make_class_contrast_table(
    patient_class,
    global_stats,
    top_n=SHAP_TOP_N_CLASS
)


print(
    f"Original SHAP features: "
    f"{len(raw_shap['feature_names'])}"
)

print(
    f"Grouped SHAP features: "
    f"{len(global_stats)}"
)

print(
    f"Patients: "
    f"{predictions['origin'].nunique()}"
)


# ============================================================
# SAVE GROUPED DATA
# ============================================================

grouped["group_table"].to_csv(
    OUTPUT_DIR
    / "figure4_SHAP_group_definition.csv",
    index=False
)

global_stats.to_csv(
    OUTPUT_DIR
    / "figure4_grouped_SHAP_importance.csv",
    index=False
)

patient_delta.to_csv(
    OUTPUT_DIR
    / "figure4_grouped_SHAP_patient_delta.csv",
    index=False
)

patient_class.to_csv(
    OUTPUT_DIR
    / "figure4_grouped_SHAP_patient_class.csv",
    index=False
)

class_contrast.to_csv(
    OUTPUT_DIR
    / "figure4_grouped_SHAP_class_contrast.csv",
    index=False
)


# ============================================================
# MAIN FIGURE
# ============================================================

fig, roc_data = build_figure(
    predictions,
    scores,
    global_stats,
    mapping,
    figsize=FIGSIZE,
    shap_top_n=SHAP_TOP_N_MAIN
)

save_figure(
    fig,
    OUTPUT_DIR,
    "Figure4_patient_independent_grouped_SHAP",
    dpi=DPI
)

plt.show()


# ============================================================
# SAVE PERFORMANCE DATA
# ============================================================

mapping.to_csv(
    OUTPUT_DIR
    / "figure4_patient_mapping.csv",
    index=False
)

scores_labeled = (
    scores
    .rename(columns={"test_patient": "origin"})
    .merge(
        mapping,
        on="origin",
        how="left"
    )
)

scores_labeled.to_csv(
    OUTPUT_DIR
    / "figure4_patient_metrics.csv",
    index=False
)

pd.DataFrame({
    "fpr": roc_data["grid"],
    "mean_tpr": roc_data["mean_tpr"],
    "q1_tpr": roc_data["q1_tpr"],
    "q3_tpr": roc_data["q3_tpr"],
}).to_csv(
    OUTPUT_DIR
    / "figure4_macro_roc.csv",
    index=False
)


# ============================================================
# SUPPLEMENTARY — CONFUSION MATRIX
# ============================================================

if MAKE_SUPP_CONFUSION:

    fig_s1 = build_confusion_matrix_figure(
        predictions
    )

    save_figure(
        fig_s1,
        OUTPUT_DIR,
        "FigureS4_confusion_matrix",
        dpi=DPI
    )

    plt.show()


# ============================================================
# SUPPLEMENTARY — PATIENT SHAP CONSISTENCY
# ============================================================

if MAKE_SUPP_HEATMAP:

    fig_s2 = build_grouped_patient_heatmap(
        patient_delta,
        global_stats,
        mapping,
        top_n=SHAP_TOP_N_HEATMAP
    )

    save_figure(
        fig_s2,
        OUTPUT_DIR,
        "FigureS4_grouped_SHAP_patient_consistency",
        dpi=DPI
    )

    plt.show()


# ============================================================
# SUPPLEMENTARY — DEPENDENCE
# ============================================================

if MAKE_SUPP_DEPENDENCE:

    fig_s3 = build_grouped_dependence_figure(
        grouped,
        global_stats,
        top_n=SHAP_TOP_N_DEPENDENCE
    )

    save_figure(
        fig_s3,
        OUTPUT_DIR,
        "FigureS4_grouped_SHAP_dependence",
        dpi=DPI
    )

    plt.show()


# ============================================================
# SUPPLEMENTARY — CLASS CONTRAST
# ============================================================

if MAKE_SUPP_CLASS_CONTRAST:

    fig_s4 = build_class_contrast_figure(
        class_contrast
    )

    save_figure(
        fig_s4,
        OUTPUT_DIR,
        "FigureS4_grouped_SHAP_class_contrast",
        dpi=DPI
    )

    plt.show()


# ============================================================
# SUPPLEMENTARY — SPECTRAL IMPORTANCE
# ============================================================

if MAKE_SUPP_SPECTRAL_MAP:

    fig_s5 = build_grouped_spectral_map(
        global_stats
    )

    save_figure(
        fig_s5,
        OUTPUT_DIR,
        "FigureS4_grouped_spectral_importance",
        dpi=DPI
    )

    plt.show()


# ============================================================
# SUMMARY
# ============================================================

pooled_auc = roc_auc_score(
    predictions["y_true"],
    predictions["y_score"]
)

summary = pd.DataFrame([{
    "n_patients":
        predictions["origin"].nunique(),

    "macro_auc":
        roc_data["macro_auc"],

    "pooled_oof_auc":
        pooled_auc,

    "mean_patient_auc":
        scores["roc_auc"].mean(),

    "sd_patient_auc":
        scores["roc_auc"].std(),

    "median_patient_auc":
        scores["roc_auc"].median(),

    "mean_patient_balanced_accuracy":
        scores["balanced_accuracy"].mean(),

    "sd_patient_balanced_accuracy":
        scores["balanced_accuracy"].std(),

    "median_patient_balanced_accuracy":
        scores["balanced_accuracy"].median(),
}])

summary.to_csv(
    OUTPUT_DIR
    / "figure4_summary.csv",
    index=False
)


# ============================================================
# CONSOLE
# ============================================================

print("\nTop grouped Raman regions:")

print(
    global_stats[
        [
            "rank",
            "label",
            "members",
            "mean_abs_shap_macro_patient",
            "median_delta_signed_shap_loss_minus_retained",
            "direction_consistency",
        ]
    ]
    .head(15)
    .to_string(index=False)
)


print(
    f"\nMacro-average ROC-AUC: "
    f"{roc_data['macro_auc']:.3f}"
)

print(
    f"Pooled OOF ROC-AUC: "
    f"{pooled_auc:.3f}"
)

print(
    f"Mean patient ROC-AUC: "
    f"{scores['roc_auc'].mean():.3f} "
    f"± {scores['roc_auc'].std():.3f}"
)

print(
    f"Mean patient balanced accuracy: "
    f"{scores['balanced_accuracy'].mean():.3f} "
    f"± {scores['balanced_accuracy'].std():.3f}"
)


print("\nClass-specific SHAP contrast:")

print(
    class_contrast[
        [
            "label",
            "retained_mean",
            "loss_mean",
            "delta_loss_minus_retained",
        ]
    ].to_string(index=False)
)