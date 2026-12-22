from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests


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


def set_style(fontsize=16):
    plt.rcParams.update({
        "font.size": fontsize,
        "axes.titlesize": fontsize + 1,
        "axes.labelsize": fontsize,
        "xtick.labelsize": fontsize - 1,
        "ytick.labelsize": fontsize - 1,
        "legend.fontsize": fontsize - 1,
        "svg.fonttype": "none",
    })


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
        df = pd.read_pickle(Path(data_dir) / folder / spectra_file).copy()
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

        intact = pivot[intact_label].to_numpy(float)
        loss = pivot[loss_label].to_numpy(float)

        if len(intact) < 2:
            continue

        wilc = wilcoxon(
            loss,
            intact,
            alternative="two-sided",
            zero_method="wilcox",
            method="auto"
        )

        valid = (intact > 0) & (loss > 0)
        log2_fc = np.log2(loss[valid] / intact[valid])

        effect = np.median(log2_fc)

        rows.append({
            "feature": feature,
            "n_pairs": len(intact),
            "median_intact": np.median(intact),
            "median_loss": np.median(loss),
            "effect_log2_loss_over_intact": effect,
            "effect_log2_q1": np.quantile(log2_fc, 0.25),
            "effect_log2_q3": np.quantile(log2_fc, 0.75),
            "direction_consistency": np.mean(
                np.sign(log2_fc) == np.sign(effect)
            ),
            "wilcoxon_stat": wilc.statistic,
            "p_value": wilc.pvalue,
        })

    results = pd.DataFrame(rows)

    results["p_adj_bh"] = multipletests(
        results["p_value"],
        method="fdr_bh"
    )[1]

    results["significant_bh"] = results["p_adj_bh"] < 0.05

    results = (
        results
        .sort_values(["p_adj_bh", "p_value"])
        .reset_index(drop=True)
    )

    return patient_medians, results


def pretty_name(feature):
    if "_over_" in feature:
        a, b = feature.split("_over_")
        return f"{a.split('_')[-1]} / {b.split('_')[-1]} cm$^{{-1}}$"

    return f"{feature.split('_')[-1]} cm$^{{-1}}$"


def get_paired_values(
    patient_medians,
    feature,
    intact_label="positive",
    loss_label="negative",
):
    return (
        patient_medians
        .pivot(index="origin", columns="target", values=feature)
        [[intact_label, loss_label]]
        .dropna()
    )


def plot_mean_spectra(
    ax,
    df,
    wn_idx = 0,
    intact_label="positive",
    loss_label="negative",
):
    spectral_cols = df.columns[wn_idx:-2]
    wn = np.array([float(c) for c in spectral_cols])
    df = df.iloc[:, wn_idx:].copy()

    patient_spectra = (
        df.groupby(["origin", "target"])[list(spectral_cols)]
        .median()
        .reset_index()
    )

    groups = [
        (intact_label, "MLH1-retained", "tab:blue"),
        (loss_label, "MLH1-loss", "tab:red"),
    ]

    for label, name, color in groups:
        X = patient_spectra.loc[
            patient_spectra["target"] == label,
            spectral_cols
        ].to_numpy()

        mean = X.mean(axis=0)
        q1 = np.quantile(X, 0.25, axis=0)
        q3 = np.quantile(X, 0.75, axis=0)

        ax.plot(wn, mean, color=color, lw=2, label=name)
        ax.fill_between(wn, q1, q3, color=color, alpha=0.17)

    ax.set_title("Patient-level Raman spectra", loc="left")
    ax.set_ylabel("Normalized Raman intensity")
    ax.legend(frameon=False)
    ax.grid(alpha=0.15)


def plot_difference_spectrum(
    ax,
    df,
    wn_idx=0,
    intact_label="positive",
    loss_label="negative",
):
    spectral_cols = df.columns[wn_idx:-2]
    wn = np.array([float(c) for c in spectral_cols])

    patient_spectra = (
        df.groupby(["origin", "target"])[list(spectral_cols)]
        .median()
        .reset_index()
    )

    intact = (
        patient_spectra[patient_spectra["target"] == intact_label]
        .set_index("origin")[spectral_cols]
    )

    loss = (
        patient_spectra[patient_spectra["target"] == loss_label]
        .set_index("origin")[spectral_cols]
    )

    common = intact.index.intersection(loss.index)
    diff = loss.loc[common].to_numpy() - intact.loc[common].to_numpy()

    mean = diff.mean(axis=0)
    q1 = np.quantile(diff, 0.25, axis=0)
    q3 = np.quantile(diff, 0.75, axis=0)

    ax.axhline(0, color="black", lw=1)
    ax.plot(wn, mean, color="0.25", lw=2)
    ax.fill_between(wn, q1, q3, color="0.4", alpha=0.15)

    ax.set_title("Difference spectrum", loc="left")
    ax.set_xlabel("Raman shift (cm$^{-1}$)")
    ax.set_ylabel("Loss - retained")
    ax.grid(alpha=0.15)


def plot_paired_feature(
    ax,
    patient_medians,
    results,
    feature,
    intact_label="positive",
    loss_label="negative",
):
    paired = get_paired_values(
        patient_medians,
        feature,
        intact_label,
        loss_label
    )

    for _, row in paired.iterrows():
        ax.plot(
            [0, 1],
            [row[intact_label], row[loss_label]],
            color="0.75",
            lw=1
        )
        ax.scatter(
            [0, 1],
            [row[intact_label], row[loss_label]],
            color="black",
            s=25,
            zorder=3
        )

    for x, label in enumerate([intact_label, loss_label]):
        values = paired[label].values
        median = np.median(values)
        q1 = np.quantile(values, 0.25)
        q3 = np.quantile(values, 0.75)

        ax.vlines(x, q1, q3, color="black", lw=2)
        ax.hlines(median, x - 0.12, x + 0.12, color="black", lw=3)

    row = results.loc[
        results["feature"] == feature
    ].iloc[0]

    ax.set_title(pretty_name(feature))

    ax.text(
        0.04,
        0.96,
        f"q={row['p_adj_bh']:.2e}\n"
        rf"$\Delta_{{\log_2}}={row['effect_log2_loss_over_intact']:+.2f}$",
        transform=ax.transAxes,
        va="top",
        fontsize=plt.rcParams["font.size"] - 2,
        bbox=dict(
            facecolor="white",
            edgecolor="none",
            alpha=0.75
        )
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Retained", "Loss"])
    ax.set_ylabel("Patient median")
    ax.grid(alpha=0.15)


def plot_forest(ax, results, top_n=8):
    data = (
        results[
            results["feature"].str.contains("_over_")
            & results["significant_bh"]
            ]
        .assign(abs_effect=lambda x: x["effect_log2_loss_over_intact"].abs())
        .sort_values(
            ["p_adj_bh", "abs_effect"],
            ascending=[True, False]
        )
        .head(top_n)
        .sort_values("effect_log2_loss_over_intact")
    )

    y = np.arange(len(data))

    ax.axvline(0, color="black", lw=1)

    ax.hlines(
        y,
        data["effect_log2_q1"],
        data["effect_log2_q3"],
        color="0.4",
        lw=2
    )

    ax.scatter(
        data["effect_log2_loss_over_intact"],
        y,
        color="black",
        s=35
    )

    ax.set_yticks(y)
    ax.set_yticklabels([
        pretty_name(f).replace(" cm$^{-1}$", "")
        for f in data["feature"]
    ])

    ax.set_xlabel(r"Patient-level $\log_2$(loss / retained)")
    ax.set_title("Significant Raman ratios", loc="left")
    ax.grid(axis="x", alpha=0.15)


def build_figure(
    df_norm,
    patient_medians,
    results,
    top_features,
    wn_idx=0,
    figsize=(17, 12),
    forest_n=8,
):
    fig = plt.figure(figsize=figsize, constrained_layout=True)

    outer = fig.add_gridspec(3, 1)

    row1 = outer[0].subgridspec(1, 2, width_ratios=[1.9, 0.8])
    row2 = outer[1].subgridspec(1, 2, width_ratios=[1.9, 0.8])
    row3 = outer[2].subgridspec(1, 2, width_ratios=[0.8, 1.9])

    axA = fig.add_subplot(row1[0, 0])
    axC = fig.add_subplot(row1[0, 1])

    axB = fig.add_subplot(row2[0, 0], sharex=axA)
    axD = fig.add_subplot(row2[0, 1])

    axE = fig.add_subplot(row3[0, 0])
    axF = fig.add_subplot(row3[0, 1])

    plot_mean_spectra(axA, df_norm, wn_idx)
    plot_difference_spectrum(axB, df_norm, wn_idx)

    axA.tick_params(axis="x", labelbottom=False)

    for ax, feature in zip([axC, axD, axE], top_features):
        plot_paired_feature(
            ax,
            patient_medians,
            results,
            feature
        )

    plot_forest(
        axF,
        results,
        top_n=forest_n
    )

    return fig