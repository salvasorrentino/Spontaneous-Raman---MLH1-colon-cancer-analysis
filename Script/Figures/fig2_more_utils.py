from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
from matplotlib.colors import TwoSlopeNorm


RAMAN_BANDS = {
    "B0_722":   {"start": 713,  "end": 739},
    "B1_785":   {"start": 775,  "end": 795},
    "B2_853":   {"start": 820,  "end": 860},
    "B3_1003":  {"start": 992,  "end": 1010},
    "B4_1030":  {"start": 1018, "end": 1037},
    "B5_1095":  {"start": 1070, "end": 1115},
    "B6_1123":  {"start": 1117, "end": 1130},
    "B7_1150":  {"start": 1140, "end": 1160},
    "B8_1245":  {"start": 1235, "end": 1280},
    "B9_1302":  {"start": 1290, "end": 1315},
    "B10_1450": {"start": 1425, "end": 1465},
    "B11_1655": {"start": 1640, "end": 1690},
}


def set_style(fontsize=15):
    plt.rcParams.update({
        "font.size": fontsize,
        "axes.titlesize": fontsize + 1,
        "axes.labelsize": fontsize,
        "xtick.labelsize": fontsize - 1,
        "ytick.labelsize": fontsize - 1,
        "legend.fontsize": fontsize - 1,
        "svg.fonttype": "none",
    })


def save_figure(fig, out_dir, stem, dpi=600):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        out_dir / f"{stem}.png",
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        out_dir / f"{stem}.svg",
        bbox_inches="tight",
        facecolor="white",
    )


def load_dataset(
    data_dir,
    excluded_folders=None,
    spectra_file="dtf_raman_nuclei_mask.pickle",
    calibration_folder="ihc_ti_1_mad20-587_#5",
    calibration_file="arr_calibration202601.pickle",
):
    excluded_folders = excluded_folders or []

    folders = sorted([
        p.name for p in Path(data_dir).iterdir()
        if p.is_dir()
        and p.name.startswith("ihc")
        and p.name not in excluded_folders
    ])

    calibration = pd.read_pickle(
        Path(data_dir) / calibration_folder / calibration_file
    )
    spectral_names = [str(x) for x in np.round(calibration[300:], 1)]

    dfs = []
    for folder in folders:
        df = pd.read_pickle(
            Path(data_dir) / folder / spectra_file
        ).copy()
        df.columns = spectral_names + list(df.columns[-2:])
        dfs.append(df)

    df_all = pd.concat(dfs, ignore_index=True)

    spectral_cols = df_all.columns[:-2]
    X = df_all[spectral_cols].to_numpy(dtype=float)

    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1
    X = X / norms

    df_norm = pd.DataFrame(X, columns=spectral_cols)
    df_norm["target"] = df_all["target"].values
    df_norm["origin"] = df_all["origin"].values

    return df_norm, folders


def calculate_features(df):
    spectral_cols = df.columns[:-2]
    wn = np.array([float(c) for c in spectral_cols])
    X = df[spectral_cols].to_numpy(dtype=float)

    out = df[["origin", "target"]].copy()

    for name, limits in RAMAN_BANDS.items():
        mask = (wn >= limits["start"]) & (wn <= limits["end"])
        out[name] = np.trapezoid(X[:, mask], x=wn[mask], axis=1)

    bands = list(RAMAN_BANDS)

    for b1, b2 in combinations(bands, 2):
        out[f"{b1}_over_{b2}"] = out[b1] / out[b2].replace(0, np.nan)

    return out


def patient_level_statistics(
    df,
    intact_label="positive",
    loss_label="negative",
):
    features = [c for c in df.columns if c not in ["origin", "target"]]

    patient_medians = (
        df.groupby(["origin", "target"])[features]
        .median()
        .reset_index()
    )

    rows = []

    for feature in features:
        pivot = (
            patient_medians
            .pivot(index="origin", columns="target", values=feature)
            [[intact_label, loss_label]]
            .dropna()
        )

        retained = pivot[intact_label].values
        loss = pivot[loss_label].values

        p = wilcoxon(loss, retained).pvalue

        valid = (retained > 0) & (loss > 0)
        log2_fc = np.log2(loss[valid] / retained[valid])

        rows.append({
            "feature": feature,
            "p": p,
            "effect": np.median(log2_fc),
            "q1": np.quantile(log2_fc, 0.25),
            "q3": np.quantile(log2_fc, 0.75),
        })

    results = pd.DataFrame(rows)
    results["q"] = multipletests(results["p"], method="fdr_bh")[1]

    return patient_medians, results.sort_values("q").reset_index(drop=True)


def band_number(name):
    return name.split("_")[-1]


def ratio_label(feature, with_unit=False):
    a, b = feature.split("_over_")
    txt = f"{band_number(a)} / {band_number(b)}"
    return txt + (" cm$^{-1}$" if with_unit else "")


def significance_stars(q):
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    if q < 0.05:
        return "*"
    return ""


def get_paired_table(
    patient_medians,
    feature,
    intact_label="positive",
    loss_label="negative",
):
    paired = (
        patient_medians
        .pivot(index="origin", columns="target", values=feature)
        [[intact_label, loss_label]]
        .dropna()
        .copy()
    )

    paired.columns = ["retained", "loss"]
    paired["log2_fc"] = np.nan

    valid = (paired["retained"] > 0) & (paired["loss"] > 0)
    paired.loc[valid, "log2_fc"] = np.log2(
        paired.loc[valid, "loss"] / paired.loc[valid, "retained"]
    )

    return paired


# ============================================================
# TRIANGULAR MATRIX
# ============================================================

def plot_triangular_matrix(
    ax,
    results,
    band_order=None,
    q_threshold=0.05,
    cmap="coolwarm",
):
    if band_order is None:
        band_order = list(RAMAN_BANDS)

    n = len(band_order)
    effects = np.full((n, n), np.nan)
    qvalues = np.full((n, n), np.nan)

    idx = {band: i for i, band in enumerate(band_order)}

    ratios = results[results["feature"].str.contains("_over_")]

    for _, row in ratios.iterrows():
        num, den = row["feature"].split("_over_")
        i = idx[num]
        j = idx[den]
        effects[i, j] = row["effect"]
        qvalues[i, j] = row["q"]

    vmax = np.nanmax(np.abs(effects))
    if not np.isfinite(vmax) or vmax == 0:
        vmax = 1.0

    im = ax.imshow(
        effects,
        cmap=cmap,
        norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    )

    labels = [band_number(b) for b in band_order]

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90)
    ax.set_yticklabels(labels)

    ax.set_xlabel("Denominator band (cm$^{-1}$)")
    ax.set_ylabel("Numerator band (cm$^{-1}$)")
    ax.set_title("Triangular matrix of Raman band ratios")

    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="0.85", linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False)

    for i in range(n):
        for j in range(n):
            q = qvalues[i, j]
            if np.isfinite(q) and q < q_threshold:
                ax.text(
                    j, i,
                    significance_stars(q),
                    ha="center",
                    va="center",
                    fontweight="bold"
                )

    return im


# ============================================================
# PATIENT x FEATURE HEATMAP
# ============================================================

def plot_patient_feature_heatmap(
    ax,
    patient_medians,
    results,
    top_n=25,
    q_threshold=0.05,
    selected_features=None,
    cmap="coolwarm",
):
    if selected_features is None:
        selected_results = (
            results[
                results["feature"].str.contains("_over_")
                & (results["q"] < q_threshold)
            ]
            .sort_values("q")
            .head(top_n)
        )
        selected_features = selected_results["feature"].tolist()
    else:
        selected_results = results[
            results["feature"].isin(selected_features)
        ].copy()

    data = {}

    for feature in selected_features:
        paired = get_paired_table(patient_medians, feature)
        data[feature] = paired["log2_fc"]

    heatmap_df = pd.DataFrame(data)
    X = heatmap_df.to_numpy(dtype=float)

    vmax = np.nanmax(np.abs(X))
    if not np.isfinite(vmax) or vmax == 0:
        vmax = 1.0

    im = ax.imshow(
        X,
        aspect="auto",
        cmap=cmap,
        norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    )

    ax.set_xticks(range(len(selected_features)))
    ax.set_yticks(range(len(heatmap_df)))

    ax.set_xticklabels(
        [ratio_label(f) for f in selected_features],
        rotation=90
    )
    ax.set_yticklabels([f"P_{i+1}" for i in range(heatmap_df.shape[0])])

    ax.set_xlabel("Significant ratio features")
    ax.set_ylabel("Patient")
    ax.set_title("Patient × feature heatmap")

    return im, heatmap_df, selected_results


# ============================================================
# MULTI-PANEL PAIRED FEATURE PLOTS
# ============================================================

def plot_paired_feature_grid(
    patient_medians,
    results,
    selected_features=None,
    top_n=6,
    q_threshold=0.05,
    ncols=3,
    figsize=(15, 8),
    intact_label="positive",
    loss_label="negative",
):
    if selected_features is None:
        selected = (
            results[
                results["feature"].str.contains("_over_")
                & (results["q"] < q_threshold)
            ]
            .assign(abs_effect=lambda x: x["effect"].abs())
            .sort_values(["q", "abs_effect"], ascending=[True, False])
            .head(top_n)
        )
        selected_features = selected["feature"].tolist()
    else:
        selected = results[results["feature"].isin(selected_features)].copy()
        selected = selected.set_index("feature").loc[selected_features].reset_index()

    n = len(selected_features)
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=figsize,
        squeeze=False,
        constrained_layout=True
    )

    retained_color = "#4C78A8"
    loss_color = "#D65F5F"
    line_color = "0.75"

    flat_axes = axes.ravel()

    for ax, feature in zip(flat_axes, selected_features):
        paired = get_paired_table(
            patient_medians,
            feature,
            intact_label=intact_label,
            loss_label=loss_label
        )

        row = selected[selected["feature"] == feature].iloc[0]

        for _, r in paired.iterrows():
            ax.plot(
                [0, 1],
                [r["retained"], r["loss"]],
                color=line_color,
                lw=1.2,
                zorder=1
            )
            ax.scatter(0, r["retained"], s=26, color=retained_color, zorder=2)
            ax.scatter(1, r["loss"], s=26, color=loss_color, zorder=2)

        for xpos, col in zip([0, 1], ["retained", "loss"]):
            vals = paired[col].values
            med = np.median(vals)
            q1 = np.quantile(vals, 0.25)
            q3 = np.quantile(vals, 0.75)

            ax.vlines(xpos, q1, q3, color="black", lw=2.0, zorder=3)
            ax.hlines(med, xpos - 0.10, xpos + 0.10, color="black", lw=2.6, zorder=3)

        ax.set_title(ratio_label(feature, with_unit=True), pad=8)

        ax.text(
            0.04,
            0.96,
            f"q={row['q']:.2e}\n"
            rf"$\Delta_{{\log_2}}={row['effect']:+.2f}$",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=plt.rcParams["font.size"] - 2,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75)
        )

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Retained", "Loss"], rotation=12)
        ax.set_ylabel("Patient median")
        ax.grid(alpha=0.15)

    for ax in flat_axes[n:]:
        ax.axis("off")

    return fig, axes, selected_features