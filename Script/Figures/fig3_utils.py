from pathlib import Path
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    auc,
    confusion_matrix,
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

    fig.savefig(
        output_dir / f"{name}.png",
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        output_dir / f"{name}.svg",
        bbox_inches="tight",
        facecolor="white",
    )


def load_results(predictions_path, patient_summary_path, fold_scores_path):
    predictions = pd.read_csv(predictions_path)
    patient_summary = pd.read_csv(patient_summary_path)
    fold_scores = pd.read_csv(fold_scores_path)

    if "origin" not in patient_summary.columns:
        patient_summary["origin"] = patient_summary["patient"].astype(str)

    if "origin" not in fold_scores.columns:
        fold_scores["origin"] = fold_scores["patient"].astype(str)

    for df in [predictions, patient_summary, fold_scores]:
        df["origin"] = df["origin"].astype(str)

    return predictions, patient_summary, fold_scores


# ============================================================
# PATIENT LABELS
# ============================================================

def make_patient_mapping(predictions):
    patients = sorted(predictions["origin"].unique())

    return pd.DataFrame({
        "origin": patients,
        "patient_label": [f"P{i + 1}" for i in range(len(patients))]
    })


def add_patient_labels(df, mapping):
    return df.merge(
        mapping,
        on="origin",
        how="left"
    )


def sort_patient_labels(df):
    df = df.copy()

    df["_patient_number"] = (
        df["patient_label"]
        .str.extract(r"(\d+)")
        .astype(int)
    )

    return (
        df.sort_values("_patient_number")
        .drop(columns="_patient_number")
        .reset_index(drop=True)
    )


# ============================================================
# ROC
# ============================================================

def prepare_macro_roc(predictions, mapping, n_points=301):
    grid = np.linspace(0, 1, n_points)
    curves = []
    interp_tprs = []

    label_map = dict(
        zip(mapping["origin"], mapping["patient_label"])
    )

    for patient, g in predictions.groupby("origin"):
        if g["y_true"].nunique() < 2:
            continue

        fpr, tpr, _ = roc_curve(
            g["y_true"],
            g["y_score"]
        )

        patient_auc = roc_auc_score(
            g["y_true"],
            g["y_score"]
        )

        interp = np.interp(
            grid,
            fpr,
            tpr
        )

        interp[0] = 0
        interp[-1] = 1

        interp_tprs.append(interp)

        curves.append({
            "origin": patient,
            "patient_label": label_map[patient],
            "fpr": fpr,
            "tpr": tpr,
            "auc": patient_auc,
        })

    interp_tprs = np.vstack(interp_tprs)

    mean_tpr = np.mean(interp_tprs, axis=0)
    q1_tpr = np.quantile(interp_tprs, 0.25, axis=0)
    q3_tpr = np.quantile(interp_tprs, 0.75, axis=0)

    mean_tpr[0], mean_tpr[-1] = 0, 1
    q1_tpr[0], q1_tpr[-1] = 0, 1
    q3_tpr[0], q3_tpr[-1] = 0, 1

    return {
        "grid": grid,
        "mean_tpr": mean_tpr,
        "q1_tpr": q1_tpr,
        "q3_tpr": q3_tpr,
        "macro_auc": auc(grid, mean_tpr),
        "curves": curves,
    }


def plot_macro_roc(ax, roc_data):
    # Individual patients, very light
    for curve in roc_data["curves"]:
        ax.plot(
            curve["fpr"],
            curve["tpr"],
            color="0.75",
            lw=0.8,
            alpha=0.20,
        )

    # Inter-patient IQR
    ax.fill_between(
        roc_data["grid"],
        roc_data["q1_tpr"],
        roc_data["q3_tpr"],
        alpha=0.16,
        label="Inter-patient IQR",
    )

    # Macro curve
    ax.plot(
        roc_data["grid"],
        roc_data["mean_tpr"],
        lw=2.8,
        label=f"Macro-average AUC = {roc_data['macro_auc']:.2f}",
    )

    ax.plot(
        [0, 1],
        [0, 1],
        "--",
        color="0.55",
        lw=1.2,
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Within-patient ROC", loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.12)


# ============================================================
# PAIRED PREDICTION SCORES
# ============================================================

def prepare_paired_scores(predictions, mapping):
    scores = (
        predictions
        .groupby(["origin", "y_true"])["y_score"]
        .median()
        .unstack()
        .dropna()
        .reset_index()
        .rename(columns={
            0: "retained_score",
            1: "loss_score"
        })
    )

    scores = add_patient_labels(
        scores,
        mapping
    )

    return sort_patient_labels(scores)


def plot_paired_scores(ax, paired_scores):
    # One line per patient
    for _, row in paired_scores.iterrows():
        ax.plot(
            [0, 1],
            [
                row["retained_score"],
                row["loss_score"]
            ],
            color="0.72",
            lw=1.2,
            zorder=1,
        )

    ax.scatter(
        np.zeros(len(paired_scores)),
        paired_scores["retained_score"],
        s=42,
        color="tab:blue",
        zorder=3,
    )

    ax.scatter(
        np.ones(len(paired_scores)),
        paired_scores["loss_score"],
        s=42,
        color="tab:red",
        zorder=3,
    )

    # Median + IQR across patients
    for x, col in enumerate([
        "retained_score",
        "loss_score"
    ]):
        values = paired_scores[col]

        median = values.median()
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)

        ax.vlines(
            x,
            q1,
            q3,
            color="black",
            lw=2.5,
            zorder=4,
        )

        ax.hlines(
            median,
            x - 0.10,
            x + 0.10,
            color="black",
            lw=3,
            zorder=4,
        )

    ax.set_xticks([0, 1])
    ax.set_xticklabels([
        "MLH1-retained",
        "MLH1-loss"
    ])

    ax.set_xlim(-0.25, 1.25)
    ax.set_ylim(0, 1)

    ax.set_ylabel(
        "Median predicted P(MLH1-loss)"
    )

    ax.set_title(
        "Within-patient phenotype separation",
        loc="left"
    )

    ax.grid(
        axis="y",
        alpha=0.12
    )


# ============================================================
# PERFORMANCE ACROSS PATIENTS
# ============================================================

def plot_patient_performance(ax, patient_summary):
    data = sort_patient_labels(
        patient_summary
    )

    x = np.arange(len(data))
    width = 0.36

    ax.bar(
        x - width / 2,
        data["balanced_accuracy"],
        width=width,
        label="Balanced accuracy",
    )

    ax.bar(
        x + width / 2,
        data["roc_auc"],
        width=width,
        label="ROC-AUC",
    )

    ax.axhline(
        0.5,
        color="0.55",
        ls="--",
        lw=1,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(data["patient_label"])

    ax.set_ylim(0, 1)
    ax.set_xlabel("Patient")
    ax.set_ylabel("Performance")

    ax.set_title(
        "Within-patient performance across the cohort",
        loc="left"
    )

    # Above the plot, not over the bars
    ax.legend(
        frameon=False,
        ncol=2,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
    )

    ax.grid(
        axis="y",
        alpha=0.12
    )


# ============================================================
# MAIN FIGURE
# ============================================================

def build_figure(
    predictions,
    patient_summary,
    mapping,
    figsize=(15, 9),
):
    roc_data = prepare_macro_roc(
        predictions,
        mapping
    )

    paired_scores = prepare_paired_scores(
        predictions,
        mapping
    )

    patient_summary = add_patient_labels(
        patient_summary,
        mapping
    )

    fig = plt.figure(
        figsize=figsize,
        constrained_layout=True
    )

    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1, 1.05]
    )

    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, :])

    plot_macro_roc(
        axA,
        roc_data
    )

    plot_paired_scores(
        axB,
        paired_scores
    )

    plot_patient_performance(
        axC,
        patient_summary
    )

    return fig, roc_data, paired_scores


# ============================================================
# SUPPLEMENTARY — INDIVIDUAL ROC CURVES
# ============================================================

def build_patient_roc_figure(
    predictions,
    mapping,
    ncols=3,
    figsize_per_panel=(4.1, 3.4),
):
    data = add_patient_labels(
        predictions,
        mapping
    )

    patients = mapping["patient_label"].tolist()
    nrows = math.ceil(len(patients) / ncols)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(
            figsize_per_panel[0] * ncols,
            figsize_per_panel[1] * nrows
        ),
        constrained_layout=True
    )

    axes = np.atleast_1d(axes).ravel()

    for ax, patient_label in zip(axes, patients):
        g = data[
            data["patient_label"] == patient_label
        ]

        fpr, tpr, _ = roc_curve(
            g["y_true"],
            g["y_score"]
        )

        patient_auc = roc_auc_score(
            g["y_true"],
            g["y_score"]
        )

        ax.plot(
            fpr,
            tpr,
            lw=2
        )

        ax.plot(
            [0, 1],
            [0, 1],
            "--",
            color="0.7",
            lw=1
        )

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        ax.set_title(
            f"{patient_label}  |  AUC = {patient_auc:.2f}"
        )

        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.grid(alpha=0.12)

    for ax in axes[len(patients):]:
        ax.axis("off")

    return fig


# ============================================================
# SUPPLEMENTARY — FOLD STABILITY
# ============================================================

def build_fold_stability_figure(
    fold_scores,
    patient_summary,
    mapping,
    figsize=(15, 7),
):
    folds = add_patient_labels(
        fold_scores,
        mapping
    )

    summary = add_patient_labels(
        patient_summary,
        mapping
    )

    folds = sort_patient_labels(folds)
    summary = sort_patient_labels(summary)

    labels = mapping["patient_label"].tolist()
    label_to_x = {
        label: i
        for i, label in enumerate(labels)
    }

    offsets = {
        1: -0.18,
        2: -0.06,
        3: 0.06,
        4: 0.18,
    }

    fig, axes = plt.subplots(
        1,
        2,
        figsize=figsize,
        constrained_layout=True
    )

    panels = [
        ("balanced_accuracy", "Balanced accuracy"),
        ("roc_auc", "ROC-AUC"),
    ]

    for ax, (metric, title) in zip(axes, panels):
        first = True

        for _, row in folds.iterrows():
            x = (
                label_to_x[row["patient_label"]]
                + offsets.get(int(row["fold"]), 0)
            )

            ax.scatter(
                x,
                row[metric],
                s=28,
                color="0.60",
                alpha=0.65,
                label="Outer folds" if first else None,
            )

            first = False

        ax.scatter(
            [
                label_to_x[label]
                for label in summary["patient_label"]
            ],
            summary[metric],
            marker="D",
            s=55,
            color="black",
            label="Patient-level OOF",
            zorder=3,
        )

        ax.axhline(
            0.5,
            color="0.65",
            ls="--",
            lw=1
        )

        ax.set_xticks(
            np.arange(len(labels))
        )

        ax.set_xticklabels(
            labels,
            rotation=45,
            ha="right"
        )

        ax.set_ylim(0, 1)
        ax.set_xlabel("Patient")
        ax.set_ylabel("Performance")
        ax.set_title(title, loc="left")
        ax.grid(axis="y", alpha=0.12)

    axes[0].legend(frameon=False)

    return fig


# ============================================================
# SUPPLEMENTARY — CONFUSION MATRIX
# ============================================================

def build_confusion_matrix_figure(
    predictions,
    figsize=(6, 5.5),
):
    cm = confusion_matrix(
        predictions["y_true"],
        predictions["y_pred"],
        labels=[0, 1]
    )

    row_sum = cm.sum(
        axis=1,
        keepdims=True
    )

    cm_norm = cm / row_sum

    fig, ax = plt.subplots(
        figsize=figsize
    )

    ax.imshow(
        cm_norm,
        vmin=0,
        vmax=1,
        cmap="Blues"
    )

    for i in range(2):
        for j in range(2):
            value = cm_norm[i, j]

            ax.text(
                j,
                i,
                f"{100 * value:.1f}%\n(n={cm[i, j]})",
                ha="center",
                va="center",
                weight="bold",
                color="white" if value > 0.55 else "black",
            )

    labels = [
        "Retained",
        "Loss"
    ]

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)

    ax.set_xlabel("Predicted phenotype")
    ax.set_ylabel("True phenotype")
    ax.set_title(
        "Within-patient classification agreement",
        loc="left"
    )

    fig.tight_layout()

    return fig