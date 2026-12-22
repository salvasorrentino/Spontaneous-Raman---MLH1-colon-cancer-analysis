from pathlib import Path

import matplotlib.pyplot as plt

from Scripts.Figures.fig5_utils import (
    set_style,
    save_figure,
    discover_prediction_files,
    calculate_fov_metrics,
    aggregate_patient_metrics,
    make_patient_mapping,
    add_patient_labels,
    summarize_patient_metrics,
    select_representative_cases,
    build_figure,
    build_parameter_sensitivity_figure,
    build_confusion_matrix_figure,
    build_conditional_phenotype_figure,
)


# ============================================================
# CONFIG
# ============================================================

RESULTS_DIR = Path("./results_virtual_staining")
OUTPUT_DIR = Path("./figure5_outputs")

CONDITIONAL_XLSX = RESULTS_DIR / "conditional_phenotype_metrics.xlsx"

BASE_FONTSIZE = 16
FIGSIZE = (18, 17)
DPI = 600

EXPECTED_N_PATIENTS = 15

MAIN_TOL_RADIUS = 5
MAIN_BLOCK_SIZE = 12

RADII = [1, 2, 3, 4, 5, 6, 8]
BLOCK_SIZES = [4, 8, 12, 16, 20]

# Representative examples
N_MAIN_CASES = 3
MIN_TISSUE_FRACTION = 0.55
MIN_MINORITY_PHENOTYPE_FRACTION = 0.12

# None = automatic selection
SELECTED_CASE_FILES = None

MAKE_SUPP_PARAMETER_SENSITIVITY = True
MAKE_SUPP_CONFUSION_MATRIX = True
MAKE_SUPP_CONDITIONAL_PHENOTYPE = True


# ============================================================
# LOAD + METRICS
# ============================================================

set_style(BASE_FONTSIZE)

file_table = discover_prediction_files(RESULTS_DIR)

print(f"Prediction files: {len(file_table)}")
print(f"Patients: {file_table['patient'].nunique()}")

if EXPECTED_N_PATIENTS is not None and file_table["patient"].nunique() != EXPECTED_N_PATIENTS:
    print(
        f"WARNING: expected {EXPECTED_N_PATIENTS} patients, "
        f"found {file_table['patient'].nunique()}."
    )

print("\nCalculating virtual staining metrics...")

fov_metrics = calculate_fov_metrics(file_table, RADII, BLOCK_SIZES)
patient_metrics = aggregate_patient_metrics(fov_metrics)
mapping = make_patient_mapping(patient_metrics)

patient_metrics_labeled = add_patient_labels(patient_metrics, mapping)
table3_summary = summarize_patient_metrics(patient_metrics)


# ============================================================
# SELECT MAIN EXAMPLES
# ============================================================

selected_cases = select_representative_cases(
    fov_metrics,
    tol_radius=MAIN_TOL_RADIUS,
    block_size=MAIN_BLOCK_SIZE,
    n_cases=N_MAIN_CASES,
    min_tissue_fraction=MIN_TISSUE_FRACTION,
    min_minority_fraction=MIN_MINORITY_PHENOTYPE_FRACTION,
    selected_files=SELECTED_CASE_FILES,
)

selected_cases_labeled = add_patient_labels(selected_cases, mapping)

print("\nSelected cases:")

print(
    selected_cases_labeled[
        [
            "patient_label",
            "patient",
            "fov",
            "composite_score",
            "tissue_fraction",
            "minority_phenotype_fraction",
            f"tol_r{MAIN_TOL_RADIUS}",
            f"block_phen_{MAIN_BLOCK_SIZE}",
            f"block_comp_{MAIN_BLOCK_SIZE}",
        ]
    ].to_string(index=False)
)


# ============================================================
# OUTPUT DIR
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# MAIN FIGURE 5
# ============================================================

fig = build_figure(
    selected_cases,
    patient_metrics,
    mapping,
    tol_radius=MAIN_TOL_RADIUS,
    block_size=MAIN_BLOCK_SIZE,
    figsize=FIGSIZE,
)

save_figure(fig, OUTPUT_DIR, "Figure5_virtual_MLH1_staining", dpi=DPI)
plt.show()


# ============================================================
# SAVE TABLES
# ============================================================

file_table.to_csv(OUTPUT_DIR / "figure5_prediction_files.csv", index=False)
fov_metrics.to_csv(OUTPUT_DIR / "figure5_metrics_per_FOV.csv", index=False)
patient_metrics_labeled.to_csv(OUTPUT_DIR / "figure5_metrics_per_patient.csv", index=False)
selected_cases_labeled.to_csv(OUTPUT_DIR / "figure5_selected_cases.csv", index=False)
mapping.to_csv(OUTPUT_DIR / "figure5_patient_mapping.csv", index=False)
table3_summary.to_csv(OUTPUT_DIR / "table3_virtual_staining_summary.csv", index=False)


# ============================================================
# SUPPLEMENTARY
# ============================================================

if MAKE_SUPP_PARAMETER_SENSITIVITY:
    fig = build_parameter_sensitivity_figure(patient_metrics, RADII, BLOCK_SIZES)
    save_figure(fig, OUTPUT_DIR, "FigureS5_metric_parameter_sensitivity", dpi=DPI)
    plt.show()

if MAKE_SUPP_CONFUSION_MATRIX:
    fig = build_confusion_matrix_figure(file_table)
    save_figure(fig, OUTPUT_DIR, "FigureS5_strict_confusion_matrix", dpi=DPI)
    plt.show()

if MAKE_SUPP_CONDITIONAL_PHENOTYPE:
    if CONDITIONAL_XLSX.exists():
        fig = build_conditional_phenotype_figure(CONDITIONAL_XLSX)
        save_figure(fig, OUTPUT_DIR, "FigureS5_conditional_phenotype", dpi=DPI)
        plt.show()
    else:
        print(f"\nConditional phenotype Excel not found: {CONDITIONAL_XLSX}")


# ============================================================
# SUMMARY
# ============================================================

print("\nMain Figure 5 metrics across patients:")

for metric in [
    f"tol_r{MAIN_TOL_RADIUS}",
    f"block_phen_{MAIN_BLOCK_SIZE}",
    f"block_comp_{MAIN_BLOCK_SIZE}",
    "conditional_balanced_accuracy",
    "phenotype_roc_auc",
]:
    x = patient_metrics[metric].dropna()

    print(
        f"{metric:32s} "
        f"mean={x.mean():.3f}, "
        f"SD={x.std():.3f}, "
        f"median={x.median():.3f}, "
        f"IQR=[{x.quantile(0.25):.3f}, {x.quantile(0.75):.3f}]"
    )