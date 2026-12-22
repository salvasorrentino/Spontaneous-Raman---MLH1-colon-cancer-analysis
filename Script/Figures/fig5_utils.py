from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    precision_recall_fscore_support, roc_auc_score, confusion_matrix
)

from Scripts.virtual_staining_additional_metrics import (
    tolerant_f1, block_phenotype_agreement,
    block_composition_agreement, phenotype_ssim
)


# ============================================================
# STYLE / IO
# ============================================================

def set_style(fontsize=16):
    plt.rcParams.update({
        "font.size": fontsize,
        "axes.titlesize": fontsize + 1,
        "axes.labelsize": fontsize,
        "xtick.labelsize": fontsize - 1,
        "ytick.labelsize": fontsize - 1,
        "legend.fontsize": fontsize - 1,
        "axes.linewidth": 1,
        "svg.fonttype": "none",
    })


def save_figure(fig, output_dir, name, dpi=600):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{name}.png", dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(output_dir / f"{name}.svg", bbox_inches="tight", facecolor="white")


# ============================================================
# LOAD PREDICTIONS
# ============================================================

def discover_prediction_files(results_dir):
    rows = []

    for path in sorted(Path(results_dir).rglob("*_prediction.npz")):
        m = re.match(r"(.+)__FOV_(.+)_prediction$", path.stem)
        if not m:
            continue

        patient, fov = m.groups()
        fold_match = re.match(r"fold_(\d+)_", path.parent.name)

        rows.append({
            "path": str(path),
            "file": path.name,
            "patient": patient,
            "fov": fov,
            "fold": int(fold_match.group(1)) if fold_match else np.nan,
        })

    if not rows:
        raise FileNotFoundError(f"No *_prediction.npz files found in {results_dir}")

    return pd.DataFrame(rows)


def load_prediction(path):
    data = np.load(path)
    return data["labels"], data["pred"], data["prob"]


# ============================================================
# METRICS
# ============================================================

def calculate_fov_metrics(file_table, radii, blocks):
    rows = []

    for _, info in file_table.iterrows():
        labels, pred, prob = load_prediction(info["path"])
        yt, yp = labels.ravel(), pred.ravel()

        row = info.to_dict()

        # Tissue composition / visual informativeness
        tissue = labels > 0
        row["tissue_fraction"] = tissue.mean()

        if tissue.any():
            loss_frac = np.mean(labels[tissue] == 1)
            retained_frac = np.mean(labels[tissue] == 2)
            row["loss_fraction_tissue"] = loss_frac
            row["retained_fraction_tissue"] = retained_frac
            row["minority_phenotype_fraction"] = min(loss_frac, retained_frac)
        else:
            row["loss_fraction_tissue"] = np.nan
            row["retained_fraction_tissue"] = np.nan
            row["minority_phenotype_fraction"] = np.nan

        # Strict 3-class metrics
        row["strict_balanced_accuracy"] = balanced_accuracy_score(yt, yp)
        row["strict_macro_f1"] = f1_score(yt, yp, labels=[0, 1, 2], average="macro", zero_division=0)

        # Tissue-only metrics, keeping original 3-class prediction
        yt_tissue, yp_tissue = yt[yt > 0], yp[yt > 0]
        row["tissue_accuracy"] = accuracy_score(yt_tissue, yp_tissue)
        row["tissue_balanced_accuracy"] = balanced_accuracy_score(yt_tissue, yp_tissue)

        precision, recall, f1, _ = precision_recall_fscore_support(
            yt_tissue, yp_tissue, labels=[1, 2], zero_division=0
        )

        row["precision_loss"], row["precision_retained"] = precision
        row["recall_loss"], row["recall_retained"] = recall
        row["dice_loss"], row["dice_retained"] = f1
        row["dice_macro_tissue"] = np.mean(f1)

        # Conditional phenotype probability
        p_loss = prob[1] / (prob[1] + prob[2] + 1e-12)

        try:
            row["phenotype_roc_auc"] = roc_auc_score(
                (labels[tissue] == 1).astype(int), p_loss[tissue]
            )
        except ValueError:
            row["phenotype_roc_auc"] = np.nan

        pred_cond = np.where(prob[1][tissue] >= prob[2][tissue], 1, 2)
        row["conditional_balanced_accuracy"] = balanced_accuracy_score(labels[tissue], pred_cond)

        for r in radii:
            row[f"tol_r{r}"] = float(tolerant_f1(labels, pred, radius=r))

        for b in blocks:
            row[f"block_phen_{b}"] = float(block_phenotype_agreement(labels, pred, block_size=b))
            row[f"block_comp_{b}"] = float(block_composition_agreement(labels, pred, block_size=b))

        row["phenotype_ssim"] = float(phenotype_ssim(labels, pred))
        rows.append(row)

    return pd.DataFrame(rows)


def aggregate_patient_metrics(fov_metrics):
    numeric = [c for c in fov_metrics.select_dtypes(include=np.number).columns if c != "fold"]
    out = fov_metrics.groupby("patient")[numeric].mean().reset_index()
    out["n_fovs"] = out["patient"].map(fov_metrics.groupby("patient").size())
    return out


def make_patient_mapping(patient_metrics):
    patients = sorted(patient_metrics["patient"].astype(str).unique())
    return pd.DataFrame({"patient": patients, "patient_label": [f"P{i + 1}" for i in range(len(patients))]})


def add_patient_labels(df, mapping):
    return df.merge(mapping, on="patient", how="left")


def sort_patient_labels(df):
    df = df.copy()
    df["_n"] = df["patient_label"].str.extract(r"(\d+)").astype(int)
    return df.sort_values("_n").drop(columns="_n").reset_index(drop=True)


def summarize_patient_metrics(patient_metrics):
    rows = []

    for metric in patient_metrics.select_dtypes(include=np.number).columns:
        if metric == "n_fovs":
            continue

        x = patient_metrics[metric].dropna()

        rows.append({
            "metric": metric,
            "n_patients": len(x),
            "mean": x.mean(),
            "sd": x.std(),
            "median": x.median(),
            "q1": x.quantile(0.25),
            "q3": x.quantile(0.75),
        })

    return pd.DataFrame(rows)


# ============================================================
# REPRESENTATIVE CASES
# ============================================================

def select_representative_cases(
    fov_metrics,
    tol_radius=5,
    block_size=12,
    n_cases=3,
    min_tissue_fraction=0.55,
    min_minority_fraction=0.12,
    selected_files=None,
):
    if selected_files is not None:
        selected = fov_metrics[fov_metrics["file"].isin(selected_files)].copy()

        if len(selected) != len(selected_files):
            missing = set(selected_files) - set(selected["file"])
            raise ValueError(f"Selected files not found: {missing}")

        return selected.set_index("file").loc[selected_files].reset_index()

    metrics = [
        f"tol_r{tol_radius}",
        f"block_phen_{block_size}",
        f"block_comp_{block_size}",
    ]

    data = fov_metrics.dropna(subset=metrics).copy()
    data["composite_score"] = data[metrics].mean(axis=1)

    eligible = data[
        (data["tissue_fraction"] >= min_tissue_fraction)
        & (data["minority_phenotype_fraction"] >= min_minority_fraction)
    ].copy()

    if eligible["patient"].nunique() < n_cases:
        eligible = data.copy()

    # Keep best eligible FOV per patient, then select top patients
    best = (
        eligible
        .sort_values(
            ["composite_score", "tissue_fraction", "minority_phenotype_fraction"],
            ascending=False
        )
        .groupby("patient", as_index=False)
        .head(1)
    )

    return (
        best
        .sort_values(
            ["composite_score", "tissue_fraction", "minority_phenotype_fraction"],
            ascending=False
        )
        .head(n_cases)
        .reset_index(drop=True)
    )


# ============================================================
# IMAGE PANELS
# ============================================================

CLASS_CMAP = ListedColormap(["white", "#d62728", "#1f77b4"])
CLASS_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], CLASS_CMAP.N)


def plot_case_column(axes, case, patient_label):
    labels, pred, prob = load_prediction(case["path"])

    axes[0].imshow(labels, cmap=CLASS_CMAP, norm=CLASS_NORM, interpolation="nearest")
    axes[1].imshow(pred, cmap=CLASS_CMAP, norm=CLASS_NORM, interpolation="nearest")

    # P(loss | phenotype): same quantity used for conditional phenotype evaluation
    p_loss = prob[1] / (prob[1] + prob[2] + 1e-12)
    p_loss = np.ma.masked_where(labels == 0, p_loss)

    cmap = plt.colormaps["RdBu_r"].copy()
    cmap.set_bad("white")

    im = axes[2].imshow(p_loss, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")

    axes[0].set_title(f"{patient_label} | FOV {case['fov']}", pad=7)

    for ax in axes:
        ax.axis("off")

    return im


# ============================================================
# PERFORMANCE PANEL
# ============================================================

def plot_patient_metric_bars(ax, patient_metrics, tol_radius=5, block_size=12):
    data = sort_patient_labels(patient_metrics)
    x, width = np.arange(len(data)), 0.25

    ax.bar(x - width, data[f"tol_r{tol_radius}"], width=width, color="tab:blue")
    ax.bar(x, data[f"block_phen_{block_size}"], width=width, color="tab:orange")
    ax.bar(x + width, data[f"block_comp_{block_size}"], width=width, color="tab:green")

    ax.set_xticks(x)
    ax.set_xticklabels(data["patient_label"])
    ax.set_ylim(0, 1)

    ax.set_xlabel("Held-out patient")
    ax.set_ylabel("Agreement")
    ax.set_title("Virtual staining performance across patients", loc="left", pad=7)
    ax.grid(axis="y", alpha=0.12)


# ============================================================
# MAIN FIGURE
# ============================================================

def build_figure(
    selected_cases,
    patient_metrics,
    mapping,
    tol_radius=5,
    block_size=12,
    figsize=(18, 17),
):
    selected_cases = add_patient_labels(selected_cases, mapping)
    patient_metrics = add_patient_labels(patient_metrics, mapping)

    fig = plt.figure(figsize=figsize)

    # Dedicated rows/columns prevent all overlaps
    gs = fig.add_gridspec(
        6, 5,
        width_ratios=[0.12, 1, 1, 1, 0.05],
        height_ratios=[0.11, 1, 1, 1, 0.13, 1.05],
        left=0.05, right=0.97, bottom=0.05, top=0.97,
        wspace=0.12, hspace=0.10
    )

    # Class legend
    ax = fig.add_subplot(gs[0, 1:4])
    ax.axis("off")
    ax.legend(
        handles=[
            Patch(facecolor="#d62728", label="MLH1-loss"),
            Patch(facecolor="#1f77b4", label="MLH1-retained"),
        ],
        frameon=False, ncol=2, loc="center"
    )

    # Row labels
    row_labels = [
        "IHC ground truth",
        "Raman virtual stain",
        "Conditional MLH1-loss probability",
    ]

    for r, label in enumerate(row_labels, start=1):
        ax = fig.add_subplot(gs[r, 0])
        ax.axis("off")
        ax.text(0.5, 0.5, label, rotation=90, ha="center", va="center")

    # Three representative cases
    axes = [[fig.add_subplot(gs[r, c]) for c in range(1, 4)] for r in range(1, 4)]

    im = None

    for c, (_, case) in enumerate(selected_cases.iterrows()):
        im = plot_case_column([axes[0][c], axes[1][c], axes[2][c]], case, case["patient_label"])

    # Dedicated colorbar
    cax = fig.add_subplot(gs[3, 4])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_ticks([0, 0.5, 1])
    cbar.set_ticklabels(["Retained", "0.5", "Loss"])
    cbar.set_label("Conditional phenotype probability")

    # Dedicated metric legend
    ax = fig.add_subplot(gs[4, 1:4])
    ax.axis("off")
    ax.legend(
        handles=[
            Patch(facecolor="tab:blue", label=f"Tolerant F1 (r={tol_radius})"),
            Patch(facecolor="tab:orange", label=f"Block phenotype ({block_size}×{block_size})"),
            Patch(facecolor="tab:green", label=f"Block composition ({block_size}×{block_size})"),
        ],
        frameon=False, ncol=3, loc="center"
    )

    # Bottom performance panel
    ax = fig.add_subplot(gs[5, :])
    plot_patient_metric_bars(ax, patient_metrics, tol_radius, block_size)

    return fig


# ============================================================
# SUPPLEMENTARY — PARAMETER SENSITIVITY
# ============================================================

def _parameter_panel(ax, patient_metrics, columns, xvalues, title, xlabel):
    data = patient_metrics[columns].to_numpy(float)

    for row in data:
        ax.plot(xvalues, row, color="0.75", lw=1, alpha=0.5)

    median = np.nanmedian(data, axis=0)
    q1 = np.nanquantile(data, 0.25, axis=0)
    q3 = np.nanquantile(data, 0.75, axis=0)

    ax.fill_between(xvalues, q1, q3, alpha=0.18, label="Inter-patient IQR")
    ax.plot(xvalues, median, marker="o", lw=2.4, label="Patient median")

    ax.set_ylim(0, 1)
    ax.set_xticks(xvalues)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Agreement")
    ax.set_title(title, loc="left")
    ax.grid(alpha=0.12)


def build_parameter_sensitivity_figure(patient_metrics, radii, blocks, figsize=(16, 5)):
    fig, axes = plt.subplots(1, 3, figsize=figsize, constrained_layout=True)

    _parameter_panel(
        axes[0], patient_metrics, [f"tol_r{x}" for x in radii], radii,
        "Tolerant F1", "Tolerance radius (pixels)"
    )

    _parameter_panel(
        axes[1], patient_metrics, [f"block_phen_{x}" for x in blocks], blocks,
        "Block phenotype agreement", "Block size (pixels)"
    )

    _parameter_panel(
        axes[2], patient_metrics, [f"block_comp_{x}" for x in blocks], blocks,
        "Block composition agreement", "Block size (pixels)"
    )

    axes[0].legend(frameon=False)
    return fig


# ============================================================
# SUPPLEMENTARY — STRICT CONFUSION MATRIX
# ============================================================

def build_confusion_matrix_figure(file_table, figsize=(7, 6)):
    y_true, y_pred = [], []

    for path in file_table["path"]:
        labels, pred, _ = load_prediction(path)
        y_true.append(labels.ravel())
        y_pred.append(pred.ravel())

    y_true, y_pred = np.concatenate(y_true), np.concatenate(y_pred)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    norm = cm / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)

    for i in range(3):
        for j in range(3):
            ax.text(
                j, i, f"{100 * norm[i, j]:.1f}%\n(n={cm[i, j]})",
                ha="center", va="center", weight="bold",
                color="white" if norm[i, j] > 0.55 else "black"
            )

    labels = ["Background", "Loss", "Retained"]

    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_yticklabels(labels)

    ax.set_xlabel("Predicted phenotype")
    ax.set_ylabel("True phenotype")
    ax.set_title("Strict virtual staining agreement", loc="left")

    fig.tight_layout()
    return fig


# ============================================================
# SUPPLEMENTARY — CONDITIONAL PHENOTYPE
# ============================================================

def build_conditional_phenotype_figure(metrics_xlsx, figsize=(14, 5.5)):
    patients = pd.read_excel(metrics_xlsx, sheet_name="per_patient")
    counts = pd.read_excel(metrics_xlsx, sheet_name="confusion_counts", index_col=0).to_numpy(int)
    norm = pd.read_excel(metrics_xlsx, sheet_name="confusion_percent", index_col=0).to_numpy(float)

    patients = patients.sort_values("patient").reset_index(drop=True)
    patients["patient_label"] = [f"P{i + 1}" for i in range(len(patients))]

    fig, axes = plt.subplots(
        1, 2, figsize=figsize,
        gridspec_kw={"width_ratios": [1.7, 1]},
        constrained_layout=True
    )

    # Per-patient conditional metrics
    ax = axes[0]
    x, width = np.arange(len(patients)), 0.36

    ax.bar(
        x - width / 2,
        patients["conditional_balanced_accuracy"],
        width=width,
        label="Balanced accuracy"
    )

    ax.bar(
        x + width / 2,
        patients["conditional_roc_auc"],
        width=width,
        label="ROC-AUC"
    )

    ax.axhline(0.5, color="0.55", ls="--", lw=1)

    ax.set_xticks(x)
    ax.set_xticklabels(patients["patient_label"])
    ax.set_ylim(0, 1)

    ax.set_xlabel("Held-out patient")
    ax.set_ylabel("Performance")
    ax.set_title("Conditional MLH1 phenotype discrimination", loc="left")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    ax.grid(axis="y", alpha=0.12)

    # Conditional confusion matrix
    ax = axes[1]
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, f"{100 * norm[i, j]:.1f}%\n(n={counts[i, j]})",
                ha="center", va="center", weight="bold",
                color="white" if norm[i, j] > 0.55 else "black"
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Retained", "Loss"])
    ax.set_yticklabels(["Retained", "Loss"])

    ax.set_xlabel("Predicted phenotype")
    ax.set_ylabel("True phenotype")
    ax.set_title("Conditional classification agreement", loc="left")

    return fig