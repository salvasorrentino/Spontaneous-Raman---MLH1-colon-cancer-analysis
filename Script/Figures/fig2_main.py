from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from Scripts.Figures.fig2_utils import (
    set_style,
    load_dataset,
    calculate_features,
    patient_level_statistics,
    build_figure,
)


# ============================================================
# CONFIG
# ============================================================

DATA_DIR = Path("../Analysis_Code_And_Data/data")
OUTPUT_DIR = Path("./figure2_outputs")

EXCLUDED_FOLDERS = []  # Optional folder names to omit.

BASE_FONTSIZE = 16
FIGSIZE = (17, 12)

TOP_N = 3
FOREST_N = 8

# None = automatic selection.
# Otherwise manually select the features shown in panels C-E.
SELECTED_FEATURES = None

# Example:
# SELECTED_FEATURES = [
#     "B3_1003_over_B4_1030",
#     "B2_853_over_B10_1450",
#     "B3_1003_over_B7_1150",
# ]


# ============================================================
# OUTPUT FOLDER
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD DATA
# ============================================================

set_style(BASE_FONTSIZE)

df_norm, folders = load_dataset(
    DATA_DIR,
    excluded_folders=EXCLUDED_FOLDERS
)

print(f"Patients included: {len(folders)}")

for folder in folders:
    print(" -", folder)


# ============================================================
# FEATURES + PATIENT-LEVEL STATISTICS
# ============================================================

df_features = calculate_features(df_norm)

patient_medians, results = patient_level_statistics(
    df_features
)


# ============================================================
# SELECT FEATURES FOR PANELS C-E
# ============================================================

if SELECTED_FEATURES is None:

    top_features = (
        results[
            results["feature"].str.contains("_over_")
            & results["significant_bh"]
        ]
        .assign(
            abs_effect=lambda x:
            x["effect_log2_loss_over_intact"].abs()
        )
        .sort_values(
            ["p_adj_bh", "abs_effect"],
            ascending=[True, False]
        )
        .head(TOP_N)["feature"]
        .tolist()
    )

else:

    top_features = SELECTED_FEATURES


print("\nFeatures selected for panels C-E:")

for feature in top_features:

    row = results.loc[
        results["feature"] == feature
    ].iloc[0]

    print(
        f"{feature}: "
        f"q={row['p_adj_bh']:.3e}, "
        f"effect={row['effect_log2_loss_over_intact']:+.3f}, "
        f"consistency={row['direction_consistency']:.2f}"
    )


# ============================================================
# SAVE ANALYSIS OUTPUTS
# ============================================================

# Complete statistical analysis
results.to_csv(
    OUTPUT_DIR / "figure2_feature_stats.csv",
    index=False
)

# Patient-level medians used for statistical comparisons
patient_medians.to_csv(
    OUTPUT_DIR / "figure2_patient_feature_summary.csv",
    index=False
)

# Exact features used in panels C-E, with their statistics
top_features_df = (
    results
    .set_index("feature")
    .loc[top_features]
    .reset_index()
)

top_features_df.to_csv(
    OUTPUT_DIR / "figure2_top_features.csv",
    index=False
)

# Exact folders/patients included
pd.DataFrame({
    "folder": folders
}).to_csv(
    OUTPUT_DIR / "included_folders.csv",
    index=False
)


# ============================================================
# FIGURE
# ============================================================

fig = build_figure(
    df_norm,
    patient_medians,
    results,
    top_features,
    wn_idx=100,
    figsize=FIGSIZE,
    forest_n=FOREST_N
)


# ============================================================
# SAVE FIGURE
# ============================================================

fig.savefig(
    OUTPUT_DIR / "Figure2_MLH1_biochemical_phenotype_prova.png",
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)

fig.savefig(
    OUTPUT_DIR / "Figure2_MLH1_biochemical_phenotype_prova.svg",
    bbox_inches="tight",
    facecolor="white"
)

plt.show()