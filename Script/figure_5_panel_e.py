from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple

from Scripts.Figures.fig5_utils import set_style


# ============================================================
# CONFIG
# ============================================================

CSV_PATH = Path("./results_virtual_staining/random_baselines_dirichlet_celllike/baseline_cohort_summary.csv")
OUTPUT_DIR = Path("./figure5_outputs")

BASE_FONTSIZE = 20
FIGSIZE = (18, 4.6)
DPI = 600

SHOW_SD = True
BAR_HEIGHT = 0.26
BAR_OFFSET = 0.18

BASELINE_METHOD = "random_spatial_dirichlet_celllike"
BASELINE_COLOR = "#B8B8B8"

METRICS = [
    ("tolerant_f1", "Tolerant F1 (r=5)", "#1f77b4"),
    ("block_phenotype_agreement", "Block phenotype\n(12×12)", "#ff7f0e"),
    ("block_composition_agreement", "Block composition\n(12×12)", "#2ca02c"),
]


# ============================================================
# PANEL E
# ============================================================

set_style(BASE_FONTSIZE)

df = pd.read_csv(CSV_PATH).set_index(["method", "metric"])

fig, ax = plt.subplots(figsize=FIGSIZE)

fig.subplots_adjust(left=0.23, right=0.86, top=0.84, bottom=0.17)

for i, (metric, label, color) in enumerate(METRICS):

    y = len(METRICS) - i - 1

    for method, offset, bar_color in [
        ("unet", BAR_OFFSET, color),
        (BASELINE_METHOD, -BAR_OFFSET, BASELINE_COLOR),
    ]:

        mean = df.loc[(method, metric), "mean"]
        sd = df.loc[(method, metric), "sd"]

        ax.barh(y + offset, mean, height=BAR_HEIGHT, color=bar_color, edgecolor="none")

        text = f"{mean:.3f} ± {sd:.3f}" if SHOW_SD else f"{mean:.3f}"

        ax.text(1.025, y + offset, text, transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=BASE_FONTSIZE)

    ax.text(-0.025, y, label, transform=ax.get_yaxis_transform(),
            ha="right", va="center", fontsize=BASE_FONTSIZE)


# ============================================================
# FORMATTING
# ============================================================

ax.set_xlim(0, 1)
ax.set_ylim(-0.42, 2.42)
ax.set_xticks(np.linspace(0, 1, 6))
ax.set_yticks([])
ax.set_xlabel("Agreement")
ax.grid(False)

for spine in ["top", "right", "left"]:
    ax.spines[spine].set_visible(False)

ax.tick_params(axis="x", length=3, pad=5)

handles = [
    tuple(Patch(facecolor=color) for _, _, color in METRICS),
    Patch(facecolor=BASELINE_COLOR),
]

fig.legend(
    handles, ["Unet Raman virtual stain", "Baseline"],
    handler_map={tuple: HandlerTuple(ndivide=None, pad=0.12)},
    loc="upper center", bbox_to_anchor=(0.55, 0.99),
    ncol=2, frameon=False, handlelength=2.4,
)

fig.text(0.025, 0.96, "E", fontsize=30, fontweight="bold", va="top")


# ============================================================
# SAVE
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

fig.savefig(OUTPUT_DIR / "Figure5_panel_E.png", dpi=DPI, facecolor="white")
fig.savefig(OUTPUT_DIR / "Figure5_panel_E.pdf", facecolor="white")

plt.show()