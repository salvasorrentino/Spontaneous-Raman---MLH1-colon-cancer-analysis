import os

import numpy as np
import pandas as pd

from itertools import combinations
from pathlib import Path

# from Scripts.model_debugging_pca import dtf_bands_and_ratios

str_file = r"dtf_raman_nuclei_mask.pickle"
str_data = r"../Analysis_Code_And_Data/data"

lst_fold = [p.name for p in Path(str_data).iterdir() if p.is_dir() and p.name.startswith('ihc')]

arr_calibration = pd.read_pickle(r"../Analysis_Code_And_Data/data/ihc_ti_1_mad20-587_#5/arr_calibration202601.pickle")

dfs = []

for str_fold in lst_fold:
    str_path = os.path.join(str_data, str_fold, str_file)
    df = pd.read_pickle(str_path).copy()

    # Build new column names safely
    calib_cols = [str(c) for c in np.round(arr_calibration[300:], 1)]
    df.columns = calib_cols + list(df.columns[-2:])

    dfs.append(df)

# Concatenate all dataframes
df_all = pd.concat(dfs, axis=0, ignore_index=True)

df_all_norm = df_all.iloc[:, :-2].apply(lambda x: x/np.linalg.norm(x, ord=2), axis=1)
df_all_norm['target'] = df_all['target']
df_all_norm['origin'] = df_all['origin']

raman_bands = {
        "B0_722":   {"start": 713,  "end": 739},
        "B1_785":   {"start": 775,  "end": 795},
        "B2_853":   {"start": 820,  "end": 860},
        "B3_1003":  {"start": 992,  "end": 1010},
        "B4_1030":  {"start": 1018, "end": 1037},
        "B5_1095":  {"start": 1070, "end": 1115},
        "B6_1123": {"start": 1117, "end": 1130},
        "B7_1150": {"start": 1140, "end": 1160},
        "B8_1245":  {"start": 1235, "end": 1280},
        "B9_1302":  {"start": 1290, "end": 1315},
        "B10_1450": {"start": 1425, "end": 1465},
        "B11_1655": {"start": 1640, "end": 1690},
    }

def raman_band_area(df, raman_bands=raman_bands):

    # ===== Spectral columns are assumed to be strings such as "785.2", "1003.0", etc. =====
    spectral_cols = df.columns[:-2]  # all except the last two (origin, target)
    wn = np.array([float(c) for c in spectral_cols])
    order = np.argsort(wn)
    wn = wn[order]

    # ===== Output: keep non-spectral columns and add bands =====
    df_out = df[[c for c in df.columns if c not in spectral_cols]].copy()
    spectra = df[spectral_cols].to_numpy(dtype=float)

    # ===== Calculate bands area =====
    for band_name, band_range in raman_bands.items():
        mask = (wn >= band_range["start"]) & (wn <= band_range["end"])
        df_out[band_name] = np.trapezoid(spectra[:, mask], x=wn[mask], axis=1) if mask.sum() >= 2 else np.nan

    return df_out

df_sum_bands = raman_band_area(df_all_norm, raman_bands=raman_bands)
df_sum_bands.head()


def calculate_bands_ratio(df_bands):
    # band columns start with "B"
    band_cols = [c for c in df_bands.columns if c.startswith("B")]

    # also keep non-band metadata
    df_ratio = df_bands[[c for c in df_bands.columns if c not in band_cols]].copy()

    # calculate all unique ratios
    for b1, b2 in combinations(band_cols, 2):
        ratio_name = f"{b1}_over_{b2}"
        df_ratio[ratio_name] = df_bands[b1] / df_bands[b2].replace(0, np.nan)

    return df_ratio

df_bands_ratio = calculate_bands_ratio(df_sum_bands)
df_sum_bands.head()

dtf_bands_and_ratios = pd.concat([df_sum_bands, df_bands_ratio], axis=1)
dtf_all_classifier = pd.concat([df_all_norm, dtf_bands_and_ratios], axis=1)

# pd.to_pickle(dtf_all_classifier, "data/dtf_all_classifier.pickle")
# pd.to_pickle(dtf_bands_and_ratios, "data/dtf_bands_and_ratios.pickle")


from scipy.stats import wilcoxon, mannwhitneyu, permutation_test


def analisi_statistica_per_paziente(
    df,
    patient_col="origin",
    class_col="class",
    intact_label="positive",
    loss_label="negative",
    feature_cols=None,
    permutation_stat="median"   # "median" or "mean"
):
    """Summarize features by patient and class, then run paired or unpaired statistical tests.

    The paired permutation statistic is either the median or mean of differences.
    Returns patient-level summaries and feature-level test results.
    """

    # =========================================================
    # 1) Feature selection
    # =========================================================
    if feature_cols is None:
        feature_cols = [c for c in df.columns if c.startswith("B") or "_over_" in c]

    # =========================================================
    # 2) Summary by patient and class
    # =========================================================
    grouped = df.groupby([patient_col, class_col])

    summary_parts = []

    for feat in feature_cols:
        tmp = grouped[feat].agg(
            median="median",
            q1=lambda x: x.quantile(0.25),
            q3=lambda x: x.quantile(0.75),
            n_cells="count"
        ).reset_index()

        tmp[f"{feat}_median"] = tmp["median"]
        tmp[f"{feat}_iqr"] = tmp["q3"] - tmp["q1"]
        tmp[f"{feat}_n_cells"] = tmp["n_cells"]

        tmp = tmp[[patient_col, class_col, f"{feat}_median", f"{feat}_iqr", f"{feat}_n_cells"]]
        summary_parts.append(tmp)

    # merge all features incrementally
    summary_df = summary_parts[0].copy()
    for tmp in summary_parts[1:]:
        summary_df = summary_df.merge(tmp, on=[patient_col, class_col], how="outer")

    # =========================================================
    # 3) Internal function: exact paired permutation test
    #    using sign flips of paired differences
    # =========================================================

    def exact_paired_permutation_test(x, y, stat="median"):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)

        mask = ~(np.isnan(x) | np.isnan(y))
        x = x[mask]
        y = y[mask]

        if len(x) < 2:
            return np.nan, np.nan, 0

        diffs = y - x  # loss - intact

        if stat == "median":
            statistic = lambda d, axis=-1: np.median(d, axis=axis)
        elif stat == "mean":
            statistic = lambda d, axis=-1: np.mean(d, axis=axis)
        else:
            raise ValueError("stat deve essere 'median' oppure 'mean'.")

        res = permutation_test(
            data=(diffs,),
            statistic=statistic,
            permutation_type="samples",
            alternative="two-sided",
            n_resamples=np.inf,  # test esatto
            vectorized=True
        )

        return res.statistic, res.pvalue, len(diffs)

    # =========================================================
    # 4) Test each feature
    # =========================================================
    results = []

    for feat in feature_cols:
        feat_med = f"{feat}_median"

        # pivot: rows = patients, columns = classes, values = patient medians
        pivot = summary_df.pivot(index=patient_col, columns=class_col, values=feat_med)

        # -----------------------------------------------------
        # Paired case: patients with both classes
        # -----------------------------------------------------
        paired = pivot[[c for c in [intact_label, loss_label] if c in pivot.columns]].dropna()

        wilcoxon_p = np.nan
        wilcoxon_stat = np.nan
        perm_stat_obs = np.nan
        perm_p = np.nan
        n_pairs = 0

        median_intact = np.nan
        median_loss = np.nan
        median_diff = np.nan

        if intact_label in paired.columns and loss_label in paired.columns and len(paired) >= 2:
            x = paired[intact_label].to_numpy(dtype=float)
            y = paired[loss_label].to_numpy(dtype=float)

            n_pairs = len(x)
            median_intact = np.median(x)
            median_loss = np.median(y)
            median_diff = np.median(y - x)

            # Wilcoxon paired
            try:
                wilc = wilcoxon(
                    y, x,
                    alternative="two-sided",
                    zero_method="wilcox",
                    method="exact" if len(x) <= 25 else "auto"
                )
                wilcoxon_stat = wilc.statistic
                wilcoxon_p = wilc.pvalue
            except Exception:
                wilcoxon_stat = np.nan
                wilcoxon_p = np.nan

            # Exact paired permutation test
            perm_stat_obs, perm_p, _ = exact_paired_permutation_test(
                x, y, stat=permutation_stat
            )

            test_usato = "paired"

        else:
            # -------------------------------------------------
            # Unpaired fallback: Mann–Whitney test across patients
            # -------------------------------------------------
            intact_vals = pivot[intact_label].dropna().to_numpy(dtype=float) if intact_label in pivot.columns else np.array([])
            loss_vals = pivot[loss_label].dropna().to_numpy(dtype=float) if loss_label in pivot.columns else np.array([])

            median_intact = np.median(intact_vals) if len(intact_vals) > 0 else np.nan
            median_loss = np.median(loss_vals) if len(loss_vals) > 0 else np.nan
            median_diff = median_loss - median_intact if np.isfinite(median_intact) and np.isfinite(median_loss) else np.nan

            if len(intact_vals) >= 2 and len(loss_vals) >= 2:
                mw = mannwhitneyu(loss_vals, intact_vals, alternative="two-sided")
                wilcoxon_stat = mw.statistic
                wilcoxon_p = mw.pvalue
                test_usato = "mann_whitney_fallback"
            else:
                test_usato = "not_enough_data"

        results.append({
            "feature": feat,
            "n_pairs": n_pairs,
            "median_intact": median_intact,
            "median_loss": median_loss,
            "median_diff_loss_minus_intact": median_diff,
            "test_type": test_usato,
            "wilcoxon_or_mannwhitney_stat": wilcoxon_stat,
            "wilcoxon_or_mannwhitney_p": wilcoxon_p,
            "paired_permutation_stat": perm_stat_obs,
            "paired_permutation_p": perm_p
        })

    results_df = pd.DataFrame(results)

    return summary_df, results_df

summary_df, results_df = analisi_statistica_per_paziente(
    df=df_bands_ratio,
    patient_col="origin",
    class_col="target",
    intact_label="positive",
    loss_label="negative",
    feature_cols=None,              # automatically select bands and ratios
    permutation_stat="median"       # or "mean"
)

summary_df.head()

from statsmodels.stats.multitest import multipletests
import numpy as np

def aggiungi_bh_correction(results_df, alpha=0.05):
    results_df = results_df.copy()

    # columns to correct
    pval_cols = [
        "wilcoxon_or_mannwhitney_p",
        "paired_permutation_p"
    ]

    for col in pval_cols:
        pvals = results_df[col].to_numpy(dtype=float)

        valid_mask = np.isfinite(pvals)

        # initialize output columns
        results_df[f"{col}_bh"] = np.nan
        results_df[f"{col}_bh_reject"] = False

        if valid_mask.sum() > 0:
            reject, pvals_bh, _, _ = multipletests(
                pvals[valid_mask],
                alpha=alpha,
                method="fdr_bh"
            )

            results_df.loc[valid_mask, f"{col}_bh"] = pvals_bh
            results_df.loc[valid_mask, f"{col}_bh_reject"] = reject

    return results_df

results_df2 = aggiungi_bh_correction(results_df, alpha=0.05)
results_df2.sort_values("paired_permutation_p_bh").head(20)


import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

# ============================================================
# CONFIG BASE
# ============================================================

band_order = list(raman_bands.keys())

patient_col = "origin"
class_col = "target"
intact_label = "positive"
loss_label = "negative"

pval_col = "wilcoxon_or_mannwhitney_p_bh"   # use this column after BH correction
# Alternative: use the unadjusted p-value column.

alpha = 0.05


# ============================================================
# HELPERS
# ============================================================

def parse_ratio_feature(feature_name):
    """
    Example:
    'B1_785_over_B3_1003' -> ('B1_785', 'B3_1003')
    """
    if "_over_" not in feature_name:
        return None, None
    num, den = feature_name.split("_over_")
    return num, den


def significance_stars(p):
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return ""


def get_paired_feature_table(
    summary_df,
    feature,
    patient_col="origin",
    class_col="target",
    intact_label="positive",
    loss_label="negative"
):
    """
    Return a paired DataFrame for a feature with columns:
    patient, intact, loss, delta, log2_ratio
    """
    feat_col = f"{feature}_median"
    if feat_col not in summary_df.columns:
        raise ValueError(f"Colonna {feat_col} non trovata in summary_df")

    pivot = summary_df.pivot(index=patient_col, columns=class_col, values=feat_col).copy()

    needed_cols = [intact_label, loss_label]
    for c in needed_cols:
        if c not in pivot.columns:
            pivot[c] = np.nan

    pivot = pivot[[intact_label, loss_label]].dropna().copy()
    pivot.columns = ["intact", "loss"]
    pivot["delta"] = pivot["loss"] - pivot["intact"]

    # log2(loss/intact), only when both are positive
    valid_ratio = (pivot["intact"] > 0) & (pivot["loss"] > 0)
    pivot["log2_ratio"] = np.nan
    pivot.loc[valid_ratio, "log2_ratio"] = np.log2(
        pivot.loc[valid_ratio, "loss"] / pivot.loc[valid_ratio, "intact"]
    )

    pivot = pivot.reset_index().rename(columns={patient_col: "patient"})
    return pivot


def build_patient_feature_log2ratio_matrix(
    summary_df,
    results_df,
    patient_col="origin",
    class_col="target",
    intact_label="positive",
    loss_label="negative",
    only_significant=True,
    pval_col="wilcoxon_or_mannwhitney_p_bh",
    alpha=0.05,
    top_n=None
):
    """
    Build a matrix:
    rows = patients
    columns = features
    values = patient-level log2(loss/intact)
    """
    res = results_df.copy()

    # use ratio features only
    res = res[res["feature"].str.contains("_over_", na=False)].copy()

    if only_significant and pval_col in res.columns:
        res = res[res[pval_col] < alpha].copy()

    if pval_col in res.columns:
        res = res.sort_values(pval_col, ascending=True)
    else:
        res = res.sort_values("wilcoxon_or_mannwhitney_p", ascending=True)

    if top_n is not None:
        res = res.head(top_n)

    selected_features = res["feature"].tolist()

    patient_feature_dict = {}
    for feat in selected_features:
        paired = get_paired_feature_table(
            summary_df, feat,
            patient_col=patient_col,
            class_col=class_col,
            intact_label=intact_label,
            loss_label=loss_label
        )
        patient_feature_dict[feat] = paired.set_index("patient")["log2_ratio"]

    heatmap_df = pd.DataFrame(patient_feature_dict)
    return heatmap_df, res


def compute_ratio_effects_from_summary(
    summary_df,
    ratio_features,
    patient_col="origin",
    class_col="target",
    intact_label="positive",
    loss_label="negative"
):
    """
    For each ratio feature calculate:
    effect = patient-level median log2(loss/intact)
    """
    effect_map = {}

    for feat in ratio_features:
        paired = get_paired_feature_table(
            summary_df, feat,
            patient_col=patient_col,
            class_col=class_col,
            intact_label=intact_label,
            loss_label=loss_label
        )
        effect_map[feat] = np.nanmedian(paired["log2_ratio"].to_numpy(dtype=float))

    return effect_map


# ============================================================
# 1) TRIANGULAR MATRIX OF BAND RATIOS
# ============================================================

def plot_ratio_triangular_matrix(
    summary_df,
    results_df,
    band_order,
    patient_col="origin",
    class_col="target",
    intact_label="positive",
    loss_label="negative",
    pval_col="wilcoxon_or_mannwhitney_p_bh",
    alpha=0.05,
    figsize=(10, 9),
    cmap="coolwarm",
    annotate_stars=True,
    show_only_significant_marker=True
):
    """
    Create a triangular matrix:
    rows = numerator
    columns = denominator
    cell = patient-level median log2(loss/intact) for that ratio
    """

    ratio_res = results_df[results_df["feature"].str.contains("_over_", na=False)].copy()

    # Effects from paired patient-level medians
    effect_map = compute_ratio_effects_from_summary(
        summary_df=summary_df,
        ratio_features=ratio_res["feature"].tolist(),
        patient_col=patient_col,
        class_col=class_col,
        intact_label=intact_label,
        loss_label=loss_label
    )

    n = len(band_order)
    matrix = np.full((n, n), np.nan)
    sig_matrix = np.zeros((n, n), dtype=bool)
    p_matrix = np.full((n, n), np.nan)

    band_to_idx = {b: i for i, b in enumerate(band_order)}

    for _, row in ratio_res.iterrows():
        feat = row["feature"]
        num, den = parse_ratio_feature(feat)

        if num not in band_to_idx or den not in band_to_idx:
            continue

        i = band_to_idx[num]
        j = band_to_idx[den]

        matrix[i, j] = effect_map.get(feat, np.nan)

        if pval_col in row.index and pd.notna(row[pval_col]):
            p_matrix[i, j] = row[pval_col]
            sig_matrix[i, j] = row[pval_col] < alpha

    # mask the diagonal and lower triangle
    for i in range(n):
        for j in range(n):
            if j <= i:
                matrix[i, j] = np.nan
                sig_matrix[i, j] = False
                p_matrix[i, j] = np.nan

    vmax = np.nanmax(np.abs(matrix))
    if not np.isfinite(vmax) or vmax == 0:
        vmax = 1.0

    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(matrix, cmap=cmap, norm=norm)

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(band_order, rotation=90)
    ax.set_yticklabels(band_order)

    ax.set_xlabel("Denominator band")
    ax.set_ylabel("Numerator band")
    ax.set_title("Triangular matrix of band ratios\nColor = median patient-level log2(loss/intact)")

    # light grid
    ax.set_xticks(np.arange(-.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-.5, n, 1), minor=True)
    ax.grid(which="minor", color="lightgray", linestyle="-", linewidth=0.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    # significance marker
    for i in range(n):
        for j in range(n):
            if np.isfinite(matrix[i, j]):
                if show_only_significant_marker and sig_matrix[i, j]:
                    ax.scatter(j, i, s=120, facecolors='none', edgecolors='black', linewidths=1.5)
                if annotate_stars and np.isfinite(p_matrix[i, j]):
                    stars = significance_stars(p_matrix[i, j])
                    if stars != "":
                        ax.text(j, i, stars, ha="center", va="center", fontsize=10, color="black")

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Median patient-level log2(loss/intact)")

    plt.tight_layout()
    return fig, ax


# ============================================================
# 2) PATIENT × SIGNIFICANT FEATURE HEATMAP
# ============================================================

def plot_patient_feature_heatmap(
    summary_df,
    results_df,
    patient_col="origin",
    class_col="target",
    intact_label="positive",
    loss_label="negative",
    pval_col="wilcoxon_or_mannwhitney_p_bh",
    alpha=0.05,
    top_n=29,
    figsize=(14, 6),
    cmap="coolwarm",
    sort_features_by_p=True
):
    """
    Heatmap:
    rows = patients
    columns = significant features
    values = patient-level log2(loss/intact)
    """
    heatmap_df, selected_res = build_patient_feature_log2ratio_matrix(
        summary_df=summary_df,
        results_df=results_df,
        patient_col=patient_col,
        class_col=class_col,
        intact_label=intact_label,
        loss_label=loss_label,
        only_significant=True,
        pval_col=pval_col,
        alpha=alpha,
        top_n=top_n
    )

    if heatmap_df.shape[1] == 0:
        raise ValueError("Nessuna feature significativa trovata con i criteri scelti.")

    # sort columns by p-value when available
    if sort_features_by_p and pval_col in selected_res.columns:
        ordered_features = selected_res.sort_values(pval_col)["feature"].tolist()
        ordered_features = [f for f in ordered_features if f in heatmap_df.columns]
        heatmap_df = heatmap_df[ordered_features]

    data = heatmap_df.to_numpy(dtype=float)

    vmax = np.nanmax(np.abs(data))
    if not np.isfinite(vmax) or vmax == 0:
        vmax = 1.0

    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(data, aspect="auto", cmap=cmap, norm=norm)

    ax.set_xticks(np.arange(heatmap_df.shape[1]))
    ax.set_yticks(np.arange(heatmap_df.shape[0]))
    ax.set_xticklabels(heatmap_df.columns, rotation=90)
    ax.set_yticklabels(heatmap_df.index)

    ax.set_xlabel("Significant ratio features")
    ax.set_ylabel("Patient")
    ax.set_title("Patient × feature heatmap\nValue = log2(loss/intact)")

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("log2(loss/intact)")

    plt.tight_layout()
    return fig, ax, heatmap_df


# ============================================================
# 3) PAIRED DOT PLOTS FOR TOP FEATURES
# ============================================================

def plot_top_paired_features(
    summary_df,
    results_df,
    patient_col="origin",
    class_col="target",
    intact_label="positive",
    loss_label="negative",
    pval_col="wilcoxon_or_mannwhitney_p_bh",
    top_n=6,
    figsize=(14, 8),
    sharey=False
):
    """
    Create paired dot plots for the top_n most significant features.
    """
    res = results_df.copy()
    res = res[res["feature"].str.contains("_over_", na=False)].copy()

    if pval_col in res.columns:
        res = res.sort_values(pval_col, ascending=True)
    else:
        res = res.sort_values("wilcoxon_or_mannwhitney_p", ascending=True)

    top_features = res["feature"].head(top_n).tolist()

    n = len(top_features)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, sharey=sharey)
    axes = np.atleast_1d(axes).ravel()

    for ax, feat in zip(axes, top_features):
        paired = get_paired_feature_table(
            summary_df, feat,
            patient_col=patient_col,
            class_col=class_col,
            intact_label=intact_label,
            loss_label=loss_label
        )

        x_pos = [0, 1]

        for _, row in paired.iterrows():
            ax.plot(
                x_pos,
                [row["intact"], row["loss"]],
                marker="o",
                linewidth=1.5,
                alpha=0.8
            )

        this_p = res.loc[res["feature"] == feat, pval_col].iloc[0] if pval_col in res.columns else np.nan
        stars = significance_stars(this_p)

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["MLH1-intact", "MLH1-loss"], rotation=20)
        ax.set_title(f"{feat}\n{stars}  p_adj={this_p:.3g}" if pd.notna(this_p) else feat)
        ax.set_ylabel("Patient-level median")

        ax.grid(alpha=0.25)

    # hide empty axes
    for ax in axes[n:]:
        ax.axis("off")

    plt.tight_layout()
    return fig, axes


# ============================================================
# 4) BAR PLOT OF BAND COUNTS
#    AMONG SIGNIFICANT FEATURES
# ============================================================

def plot_band_involvement_barplot(
    results_df,
    band_order,
    pval_col="wilcoxon_or_mannwhitney_p_bh",
    alpha=0.05,
    figsize=(10, 4)
):
    """
    Count significant features involving each band.
    Useful as a supporting panel.
    """
    res = results_df.copy()
    res = res[res["feature"].str.contains("_over_", na=False)].copy()

    if pval_col in res.columns:
        res = res[res[pval_col] < alpha].copy()

    counts = {b: 0 for b in band_order}

    for feat in res["feature"]:
        num, den = parse_ratio_feature(feat)
        if num in counts:
            counts[num] += 1
        if den in counts:
            counts[den] += 1

    count_df = pd.DataFrame({
        "band": list(counts.keys()),
        "count": list(counts.values())
    }).sort_values("count", ascending=False)

    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(count_df["band"], count_df["count"])
    ax.set_xticklabels(count_df["band"], rotation=90)
    ax.set_ylabel("Number of significant ratios")
    ax.set_title("Band involvement in significant ratios")
    plt.tight_layout()

    return fig, ax, count_df


# ============================================================
# USAGE EXAMPLES
# ============================================================

# 1) Triangular matrix
fig1, ax1 = plot_ratio_triangular_matrix(
    summary_df=summary_df,
    results_df=results_df2,
    band_order=band_order,
    patient_col=patient_col,
    class_col=class_col,
    intact_label=intact_label,
    loss_label=loss_label,
    pval_col=pval_col,
    alpha=alpha,
    figsize=(11, 10)
)

# 2) Patient × significant feature heatmap
fig2, ax2, heatmap_df = plot_patient_feature_heatmap(
    summary_df=summary_df,
    results_df=results_df2,
    patient_col=patient_col,
    class_col=class_col,
    intact_label=intact_label,
    loss_label=loss_label,
    pval_col=pval_col,
    alpha=alpha,
    top_n=29,
    figsize=(16, 6)
)

# 3) Paired dot plots for top features
fig3, axes3 = plot_top_paired_features(
    summary_df=summary_df,
    results_df=results_df2,
    patient_col=patient_col,
    class_col=class_col,
    intact_label=intact_label,
    loss_label=loss_label,
    pval_col=pval_col,
    top_n=6,
    figsize=(15, 8),
    sharey=False
)

# 4) Band involvement counts
fig4, ax4, count_df = plot_band_involvement_barplot(
    results_df=results_df2,
    band_order=band_order,
    pval_col=pval_col,
    alpha=alpha,
    figsize=(12, 4)
)