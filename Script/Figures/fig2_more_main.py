from pathlib import Path
import matplotlib.pyplot as plt

from Scripts.Figures.fig2_more_utils import (
    set_style,
    save_figure,
    load_dataset,
    calculate_features,
    patient_level_statistics,
    plot_triangular_matrix,
    plot_patient_feature_heatmap,
    plot_paired_feature_grid,
    RAMAN_BANDS,
)


# ============================================================
# CONFIG
# ============================================================

DATA_DIR = Path("../Analysis_Code_And_Data/data")
OUTPUT_DIR = Path("./stats_overview_outputs")

EXCLUDED_FOLDERS = []  # Optional folder names to omit.

BASE_FONTSIZE = 15
DPI = 600

TRIANGULAR_FIGSIZE = (10.5, 9)
HEATMAP_FIGSIZE = (16, 6)

Q_THRESHOLD = 0.05
BAND_ORDER = list(RAMAN_BANDS.keys())

# heatmap
HEATMAP_TOP_N = 25
HEATMAP_SELECTED_FEATURES = None

# paired grid
PAIRED_GRID_TOP_N = 6
PAIRED_GRID_SELECTED_FEATURES = None
PAIRED_GRID_NCOLS = 3
PAIRED_GRID_FIGSIZE = (15, 8)

# Example manual selection:
# PAIRED_GRID_SELECTED_FEATURES = [
#     "B0_722_over_B6_1123",
#     "B0_722_over_B5_1095",
#     "B0_722_over_B10_1450",
#     "B0_722_over_B9_1302",
#     "B0_722_over_B11_1655",
#     "B2_853_over_B10_1450",
# ]


# ============================================================
# DATA
# ============================================================

set_style(BASE_FONTSIZE)

df_norm, folders = load_dataset(
    DATA_DIR,
    excluded_folders=EXCLUDED_FOLDERS
)

print(f"Patients included: {len(folders)}")

df_features = calculate_features(df_norm)
patient_medians, results = patient_level_statistics(df_features)


# ============================================================
# FIGURE 1 - TRIANGULAR MATRIX
# ============================================================

fig1, ax1 = plt.subplots(
    figsize=TRIANGULAR_FIGSIZE,
    constrained_layout=True
)

im1 = plot_triangular_matrix(
    ax1,
    results,
    band_order=BAND_ORDER,
    q_threshold=Q_THRESHOLD,
    cmap="coolwarm"
)

cbar1 = fig1.colorbar(
    im1,
    ax=ax1,
    fraction=0.046,
    pad=0.04
)

cbar1.set_label(
    r"Median patient-level $\log_2$(loss / retained)"
)

save_figure(
    fig1,
    OUTPUT_DIR,
    "Triangular_matrix_band_ratios",
    dpi=DPI
)


# ============================================================
# FIGURE 2 - PATIENT × FEATURE HEATMAP
# ============================================================

fig2, ax2 = plt.subplots(
    figsize=HEATMAP_FIGSIZE,
    constrained_layout=True
)

im2, heatmap_df, selected_results = plot_patient_feature_heatmap(
    ax2,
    patient_medians,
    results,
    top_n=HEATMAP_TOP_N,
    q_threshold=Q_THRESHOLD,
    selected_features=HEATMAP_SELECTED_FEATURES,
    cmap="coolwarm"
)

cbar2 = fig2.colorbar(
    im2,
    ax=ax2,
    fraction=0.025,
    pad=0.04
)

cbar2.set_label(r"$\log_2$(loss / retained)")

save_figure(
    fig2,
    OUTPUT_DIR,
    "Patient_feature_heatmap",
    dpi=DPI
)


# ============================================================
# FIGURE 3 - MULTI-PANEL PAIRED PLOTS
# ============================================================

fig3, axes3, paired_features = plot_paired_feature_grid(
    patient_medians,
    results,
    selected_features=PAIRED_GRID_SELECTED_FEATURES,
    top_n=PAIRED_GRID_TOP_N,
    q_threshold=Q_THRESHOLD,
    ncols=PAIRED_GRID_NCOLS,
    figsize=PAIRED_GRID_FIGSIZE,
)

save_figure(
    fig3,
    OUTPUT_DIR,
    "Paired_feature_grid",
    dpi=DPI
)

print("\nFeatures used in paired grid:")
for f in paired_features:
    row = results.loc[results["feature"] == f].iloc[0]
    print(f"{f}: q={row['q']:.3e}, effect={row['effect']:+.3f}")

plt.show()