from pathlib import Path
import math
import re
import joblib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.colors import TwoSlopeNorm
from sklearn.metrics import roc_curve, roc_auc_score, auc, confusion_matrix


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


def load_results(model_dir):
    model_dir = Path(model_dir)
    predictions = pd.read_csv(model_dir / "predictions_lopo.csv")
    scores = pd.read_csv(model_dir / "scores_lopo.csv")
    raw_shap = joblib.load(model_dir / "shap" / "shap_oof_raw.joblib")

    predictions["origin"] = predictions["origin"].astype(str)
    scores["test_patient"] = scores["test_patient"].astype(str)

    return predictions, scores, raw_shap


# ============================================================
# PATIENT LABELS
# ============================================================

def make_patient_mapping(predictions):
    patients = sorted(predictions["origin"].unique())
    return pd.DataFrame({"origin": patients, "patient_label": [f"P{i + 1}" for i in range(len(patients))]})


def add_patient_labels(df, mapping, patient_col="origin"):
    return df.merge(mapping.rename(columns={"origin": patient_col}), on=patient_col, how="left")


def sort_patient_labels(df):
    df = df.copy()
    df["_patient_number"] = df["patient_label"].str.extract(r"(\d+)").astype(int)
    return df.sort_values("_patient_number").drop(columns="_patient_number").reset_index(drop=True)


def pretty_feature(feature):
    s = str(feature)

    if "_over_" in s:
        a, b = s.split("_over_")
        return f"{a.split('_')[-1]} / {b.split('_')[-1]} cm$^{{-1}}$"

    match = re.fullmatch(r"B\d+_(\d+(?:\.\d+)?)", s)
    if match:
        return f"{match.group(1)} cm$^{{-1}}$"

    try:
        float(s)
        return f"{s} cm$^{{-1}}$"
    except ValueError:
        return s


# ============================================================
# SHAP GROUPING
# ============================================================

def feature_shift(feature):
    """Return Raman shift for simple spectral features; ratios remain independent."""
    s = str(feature)

    if "_over_" in s:
        return None

    try:
        return float(s)
    except ValueError:
        pass

    match = re.fullmatch(r"B\d+_(\d+(?:\.\d+)?)", s)
    return float(match.group(1)) if match else None


def make_shap_groups(feature_names, tolerance=5.0):
    """
    Spectral points are grouped when the total interval spans <= 2*tolerance.
    Thus tolerance=5 gives groups spanning at most 10 cm-1.
    Ratios / engineered features remain independent.
    """
    numeric, separate = [], []

    for j, feature in enumerate(map(str, feature_names)):
        shift = feature_shift(feature)

        if shift is None:
            separate.append({"indices": [j], "members": [feature], "shifts": []})
        else:
            numeric.append((j, feature, shift))

    numeric.sort(key=lambda x: x[2])
    groups, current = [], []

    for item in numeric:
        if not current or item[2] - current[0][2] <= 2 * tolerance:
            current.append(item)
        else:
            groups.append({
                "indices": [x[0] for x in current],
                "members": [x[1] for x in current],
                "shifts": [x[2] for x in current],
            })
            current = [item]

    if current:
        groups.append({
            "indices": [x[0] for x in current],
            "members": [x[1] for x in current],
            "shifts": [x[2] for x in current],
        })

    groups.extend(separate)

    for g in groups:
        shifts = g["shifts"]

        if len(shifts) == 1:
            g["label"] = f"{shifts[0]:.1f} cm$^{{-1}}$"
            g["center"] = shifts[0]
            g["type"] = "spectral"

        elif len(shifts) > 1:
            g["label"] = f"{min(shifts):.1f}–{max(shifts):.1f} cm$^{{-1}}$"
            g["center"] = np.mean(shifts)
            g["type"] = "spectral"

        else:
            g["label"] = pretty_feature(g["members"][0])
            g["center"] = np.nan
            g["type"] = "engineered"

    return groups


def aggregate_shap(raw, tolerance=5.0):
    """
    SHAP values are summed while still signed.
    Absolute importance is calculated only afterwards.
    """
    shap_values = np.asarray(raw["shap_values"], dtype=float)
    feature_values = np.asarray(raw["feature_values"], dtype=float)
    feature_names = [str(f) for f in raw["feature_names"]]

    meta = raw["metadata"].copy().reset_index(drop=True)
    meta["origin"] = meta["origin"].astype(str)

    groups = make_shap_groups(feature_names, tolerance=tolerance)

    grouped_shap = np.column_stack([shap_values[:, g["indices"]].sum(axis=1) for g in groups])
    grouped_values = np.column_stack([feature_values[:, g["indices"]].mean(axis=1) for g in groups])

    group_table = pd.DataFrame({
        "group_id": np.arange(len(groups)),
        "label": [g["label"] for g in groups],
        "type": [g["type"] for g in groups],
        "center": [g["center"] for g in groups],
        "members": [" | ".join(g["members"]) for g in groups],
        "n_features": [len(g["indices"]) for g in groups],
    })

    return {
        "shap": grouped_shap,
        "values": grouped_values,
        "meta": meta,
        "groups": groups,
        "group_table": group_table,
    }


# ============================================================
# GROUPED SHAP STATISTICS
# ============================================================

def calculate_grouped_shap_statistics(grouped):
    S = grouped["shap"]
    meta = grouped["meta"]
    group_table = grouped["group_table"]
    patients = sorted(meta["origin"].unique())

    patient_abs_rows, patient_delta_rows, patient_class_rows = [], [], []

    for patient in patients:
        p = meta["origin"].to_numpy() == patient
        patient_abs_rows.append(np.mean(np.abs(S[p]), axis=0))

        class_means = {}

        for cls in [0, 1]:
            idx = p & (meta["y_true"].to_numpy() == cls)
            class_means[cls] = np.mean(S[idx], axis=0) if idx.sum() else np.full(S.shape[1], np.nan)

            patient_class_rows.append({
                "origin": patient,
                "y_true": cls,
                **{f"g{j}": class_means[cls][j] for j in range(S.shape[1])},
            })

        patient_delta_rows.append(class_means[1] - class_means[0])

    patient_abs = np.vstack(patient_abs_rows)
    patient_delta = np.vstack(patient_delta_rows)

    macro_abs = np.nanmean(patient_abs, axis=0)
    median_delta = np.nanmedian(patient_delta, axis=0)

    direction_consistency = []

    for j in range(S.shape[1]):
        values = patient_delta[:, j]
        values = values[np.isfinite(values)]
        ref = np.sign(median_delta[j])

        if len(values) == 0 or ref == 0:
            direction_consistency.append(np.nan)
        else:
            direction_consistency.append(np.mean(np.sign(values) == ref))

    global_stats = group_table.copy()
    global_stats["mean_abs_shap_macro_patient"] = macro_abs
    global_stats["median_delta_signed_shap_loss_minus_retained"] = median_delta
    global_stats["direction_consistency"] = direction_consistency

    global_stats = global_stats.sort_values("mean_abs_shap_macro_patient", ascending=False).reset_index(drop=True)
    global_stats.insert(0, "rank", np.arange(1, len(global_stats) + 1))

    patient_delta_df = pd.DataFrame(patient_delta, columns=[f"g{i}" for i in range(S.shape[1])])
    patient_delta_df.insert(0, "origin", patients)

    patient_class_df = pd.DataFrame(patient_class_rows)

    return global_stats, patient_delta_df, patient_class_df


def make_class_contrast_table(patient_class, global_stats, top_n=10):
    """
    For every major Raman region:
      - mean across patients is retained for numerical reference
      - median across patients is used as the plotted center
      - IQR gives variability
    """
    rows = []

    for _, row in global_stats.head(top_n).iterrows():
        gid = int(row["group_id"])
        col = f"g{gid}"

        retained = patient_class.loc[patient_class["y_true"] == 0, col].dropna()
        loss = patient_class.loc[patient_class["y_true"] == 1, col].dropna()

        rows.append({
            "group_id": gid,
            "label": row["label"],
            "importance": row["mean_abs_shap_macro_patient"],

            "retained_mean": retained.mean(),
            "retained_median": retained.median(),
            "retained_q1": retained.quantile(0.25),
            "retained_q3": retained.quantile(0.75),

            "loss_mean": loss.mean(),
            "loss_median": loss.median(),
            "loss_q1": loss.quantile(0.25),
            "loss_q3": loss.quantile(0.75),

            "delta_loss_minus_retained": loss.median() - retained.median(),
        })

    return pd.DataFrame(rows)


# ============================================================
# ROC
# ============================================================

def prepare_macro_roc(predictions, mapping, n_points=301):
    grid = np.linspace(0, 1, n_points)
    tprs, curves = [], []

    label_map = dict(zip(mapping["origin"], mapping["patient_label"]))

    for patient, g in predictions.groupby("origin"):
        if g["y_true"].nunique() < 2:
            continue

        fpr, tpr, _ = roc_curve(g["y_true"], g["y_score"])
        interp = np.interp(grid, fpr, tpr)
        interp[0], interp[-1] = 0, 1

        tprs.append(interp)

        curves.append({
            "origin": patient,
            "patient_label": label_map[patient],
            "fpr": fpr,
            "tpr": tpr,
            "auc": roc_auc_score(g["y_true"], g["y_score"]),
        })

    tprs = np.vstack(tprs)

    mean_tpr = np.mean(tprs, axis=0)
    q1_tpr = np.quantile(tprs, 0.25, axis=0)
    q3_tpr = np.quantile(tprs, 0.75, axis=0)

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
    for curve in roc_data["curves"]:
        ax.plot(curve["fpr"], curve["tpr"], color="0.75", lw=0.8, alpha=0.18)

    ax.fill_between(
        roc_data["grid"],
        roc_data["q1_tpr"],
        roc_data["q3_tpr"],
        alpha=0.16,
        label="Inter-patient IQR"
    )

    ax.plot(
        roc_data["grid"],
        roc_data["mean_tpr"],
        lw=2.8,
        label=f"Macro-average AUC = {roc_data['macro_auc']:.2f}"
    )

    ax.plot([0, 1], [0, 1], "--", color="0.55", lw=1.2)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Patient-independent ROC", loc="left")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.12)


# ============================================================
# GLOBAL SHAP — MAIN
# ============================================================

def plot_grouped_global_shap(ax, global_stats, top_n=8):
    """
    Pure global importance.
    Color does NOT encode class or SHAP direction.
    """
    data = global_stats.head(top_n).iloc[::-1]
    y = np.arange(len(data))

    ax.barh(y, data["mean_abs_shap_macro_patient"], alpha=0.85)

    ax.set_yticks(y)
    ax.set_yticklabels(data["label"])
    ax.set_xlabel("Mean absolute SHAP contribution")
    ax.set_title("Raman regions driving prediction", loc="left")
    ax.grid(axis="x", alpha=0.12)


# ============================================================
# PERFORMANCE
# ============================================================

def plot_patient_performance(ax, scores, mapping):
    data = scores.rename(columns={"test_patient": "origin"})
    data = sort_patient_labels(add_patient_labels(data, mapping))

    x = np.arange(len(data))
    width = 0.36

    ax.bar(x - width / 2, data["balanced_accuracy"], width=width, label="Balanced accuracy")
    ax.bar(x + width / 2, data["roc_auc"], width=width, label="ROC-AUC")

    ax.axhline(0.5, color="0.55", ls="--", lw=1)

    ax.set_xticks(x)
    ax.set_xticklabels(data["patient_label"])
    ax.set_ylim(0, 1)

    ax.set_xlabel("Held-out patient")
    ax.set_ylabel("Performance")
    ax.set_title("Performance across unseen patients", loc="left")

    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.01))
    ax.grid(axis="y", alpha=0.12)


# ============================================================
# MAIN FIGURE
# ============================================================

def build_figure(predictions, scores, global_stats, mapping, figsize=(15, 9), shap_top_n=8):
    roc_data = prepare_macro_roc(predictions, mapping)

    fig = plt.figure(figsize=figsize, constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], width_ratios=[0.9, 1.1])

    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, :])

    plot_macro_roc(axA, roc_data)
    plot_grouped_global_shap(axB, global_stats, top_n=shap_top_n)
    plot_patient_performance(axC, scores, mapping)

    return fig, roc_data


# ============================================================
# SUPPLEMENTARY — CONFUSION MATRIX
# ============================================================

def build_confusion_matrix_figure(predictions, figsize=(6, 5.5)):
    cm = confusion_matrix(predictions["y_true"], predictions["y_pred"], labels=[0, 1])
    cm_norm = cm / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(cm_norm, vmin=0, vmax=1, cmap="Blues")

    for i in range(2):
        for j in range(2):
            value = cm_norm[i, j]
            ax.text(
                j, i,
                f"{100 * value:.1f}%\n(n={cm[i, j]})",
                ha="center", va="center", weight="bold",
                color="white" if value > 0.55 else "black"
            )

    labels = ["Retained", "Loss"]

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)

    ax.set_xlabel("Predicted phenotype")
    ax.set_ylabel("True phenotype")
    ax.set_title("Patient-independent classification agreement", loc="left")

    fig.tight_layout()
    return fig


# ============================================================
# SUPPLEMENTARY — PATIENT SHAP CONSISTENCY
# ============================================================

def build_grouped_patient_heatmap(patient_delta, global_stats, mapping, top_n=8, figsize=(12, 7)):
    top = global_stats.head(top_n)
    group_ids = top["group_id"].astype(int).tolist()
    cols = [f"g{i}" for i in group_ids]

    data = patient_delta[["origin"] + cols].copy()
    data = sort_patient_labels(add_patient_labels(data, mapping))

    matrix = data[cols].to_numpy(float)
    vmax = np.nanmax(np.abs(matrix))

    fig, ax = plt.subplots(figsize=figsize)

    im = ax.imshow(
        matrix,
        aspect="auto",
        cmap="coolwarm",
        norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    )

    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(top["label"], rotation=45, ha="right")

    ax.set_yticks(np.arange(len(data)))
    ax.set_yticklabels(data["patient_label"])

    ax.set_xlabel("Raman region")
    ax.set_ylabel("Held-out patient")
    ax.set_title("Patient-level consistency of SHAP contributions", loc="left")

    cbar = fig.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Δ mean SHAP (loss − retained)")

    fig.tight_layout()
    return fig


# ============================================================
# SUPPLEMENTARY — DEPENDENCE
# ============================================================

def build_grouped_dependence_figure(grouped, global_stats, top_n=6, ncols=3, figsize=(14, 8)):
    S = grouped["shap"]
    X = grouped["values"]
    meta = grouped["meta"]
    top = global_stats.head(top_n)

    nrows = math.ceil(len(top) / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()

    retained = meta["y_true"].to_numpy() == 0
    loss = meta["y_true"].to_numpy() == 1

    for ax, (_, row) in zip(axes, top.iterrows()):
        j = int(row["group_id"])

        ax.scatter(X[retained, j], S[retained, j], s=7, alpha=0.15, color="tab:blue", label="Retained")
        ax.scatter(X[loss, j], S[loss, j], s=7, alpha=0.15, color="tab:red", label="Loss")

        ax.axhline(0, color="0.5", lw=1)

        ax.set_title(row["label"])
        ax.set_xlabel("Mean spectral feature value")
        ax.set_ylabel("Grouped SHAP value")
        ax.grid(alpha=0.10)

    for ax in axes[len(top):]:
        ax.axis("off")

    axes[0].legend(frameon=False)
    return fig


# ============================================================
# SUPPLEMENTARY — CLASS CONTRAST
# ============================================================

def build_class_contrast_figure(contrast, figsize=(10, 7)):
    """
    Dumbbell plot.

    Point = median patient-level signed SHAP.
    Error bar = patient-level IQR.

    Blue = true MLH1-retained cells.
    Red  = true MLH1-loss cells.
    """
    data = contrast.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(data))

    fig, ax = plt.subplots(figsize=figsize)

    # Connect medians for each Raman region
    for i, row in data.iterrows():
        ax.plot(
            [row["retained_median"], row["loss_median"]],
            [i, i],
            color="0.72",
            lw=1.5,
            zorder=1
        )

    retained_xerr = np.vstack([
        (data["retained_median"] - data["retained_q1"]).clip(lower=0),
        (data["retained_q3"] - data["retained_median"]).clip(lower=0),
    ])

    loss_xerr = np.vstack([
        (data["loss_median"] - data["loss_q1"]).clip(lower=0),
        (data["loss_q3"] - data["loss_median"]).clip(lower=0),
    ])

    ax.errorbar(
        data["retained_median"], y,
        xerr=retained_xerr,
        fmt="o", markersize=7, capsize=3,
        color="tab:blue",
        label="True MLH1-retained",
        zorder=3
    )

    ax.errorbar(
        data["loss_median"], y,
        xerr=loss_xerr,
        fmt="o", markersize=7, capsize=3,
        color="tab:red",
        label="True MLH1-loss",
        zorder=3
    )

    ax.axvline(0, color="0.4", lw=1)

    ax.set_yticks(y)
    ax.set_yticklabels(data["label"])

    ax.set_xlabel("Median SHAP contribution across patients")
    ax.set_title("Class-specific contribution of major Raman regions", loc="left")

    ax.legend(frameon=False)
    ax.grid(axis="x", alpha=0.10)

    fig.tight_layout()
    return fig


# ============================================================
# SUPPLEMENTARY — SPECTRAL IMPORTANCE
# ============================================================

def build_grouped_spectral_map(global_stats, figsize=(12, 5)):
    data = global_stats[global_stats["type"] == "spectral"].sort_values("center")

    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(
        data["center"],
        data["mean_abs_shap_macro_patient"],
        marker="o",
        lw=1.5
    )

    ax.set_xlabel("Raman shift (cm$^{-1}$)")
    ax.set_ylabel("Mean absolute SHAP contribution")
    ax.set_title("Spectral distribution of predictive importance", loc="left")
    ax.grid(alpha=0.12)

    fig.tight_layout()
    return fig