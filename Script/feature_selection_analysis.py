import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import mannwhitneyu

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix


PATIENT_COL = "origin"
TARGET_COL = "target"
TARGET_MAP = {"positive": 0, "negative": 1}
RANDOM_STATE = 42

MAX_CELLS_PER_CLASS_PER_PATIENT = 500
TOP_K_LIST = [20, 50, 75, 100, 150, 200, 300, 500, 700]

dtf_raman = pd.read_pickle(r"../Analysis_Code_And_Data/data/dtf_all_classifier.pickle")
df_model = dtf_raman.copy()
df_model.columns = df_model.columns.astype(str)
df_model = df_model.loc[:, ~df_model.columns.duplicated()]


def make_binary_target(series, target_map):
    if pd.api.types.is_numeric_dtype(series):
        values = series.astype(int)
    else:
        values = series.map(target_map)
    if values.isna().any():
        missing = series[values.isna()].unique()
        raise ValueError(f"Unknown target values: {missing}")
    return values.astype(int)


def balanced_sample_per_patient(
    dataframe,
    patient_col,
    target_col,
    max_cells_per_class_per_patient=80,
    random_state=42
):
    sampled_blocks = []

    grouped = dataframe.groupby([patient_col, target_col], sort=False)
    for (_, _), block in grouped:
        n_take = min(len(block), max_cells_per_class_per_patient)
        sampled_blocks.append(block.sample(n=n_take, random_state=random_state))

    sampled = pd.concat(sampled_blocks, axis=0)
    sampled = sampled.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    return sampled


def cliffs_delta(x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    diff = x[:, None] - y[None, :]
    return (np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y))


def specificity_score(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return tn / (tn + fp) if (tn + fp) > 0 else np.nan


def make_fast_model(n_components=10, random_state=42):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(
            n_components=n_components,
            svd_solver="randomized",
            random_state=random_state
        )),
        ("clf", LogisticRegression(
            class_weight="balanced",
            solver="liblinear",
            max_iter=2000,
            random_state=random_state
        ))
    ])


def cross_validated_summary(X, y, groups, model):
    logo = LeaveOneGroupOut()

    y_pred_all = np.zeros_like(y)

    for train_idx, test_idx in logo.split(X, y, groups=groups):
        local_model = clone(model)
        local_model.fit(X[train_idx], y[train_idx])
        y_pred_all[test_idx] = local_model.predict(X[test_idx])

    return {
        "balanced_accuracy": balanced_accuracy_score(y, y_pred_all),
        "f1_positive": f1_score(y, y_pred_all, zero_division=0),
        "specificity_negative": specificity_score(y, y_pred_all)
    }

debug_dataframe = balanced_sample_per_patient(
    dataframe=df_model.copy(),
    patient_col=PATIENT_COL,
    target_col=TARGET_COL,
    max_cells_per_class_per_patient=MAX_CELLS_PER_CLASS_PER_PATIENT,
    random_state=RANDOM_STATE
)

feature_columns = [c for c in debug_dataframe.columns if c not in [PATIENT_COL, TARGET_COL]]

X_debug = debug_dataframe[feature_columns].to_numpy(dtype=np.float32)
y_debug = make_binary_target(debug_dataframe[TARGET_COL], TARGET_MAP).to_numpy()
groups_debug = debug_dataframe[PATIENT_COL].astype(str).to_numpy()

print("Cells:", len(debug_dataframe))
print("Features:", len(feature_columns))
print("Patients:", pd.Series(groups_debug).nunique())

patient_list = np.unique(groups_debug)

feature_rows = []

for j, feat in enumerate(feature_columns):
    deltas = []
    pvals = []

    for patient in patient_list:
        mask_patient = groups_debug == patient
        x_patient = X_debug[mask_patient, j]
        y_patient = y_debug[mask_patient]

        x_pos = x_patient[y_patient == 1]
        x_neg = x_patient[y_patient == 0]

        if len(x_pos) < 3 or len(x_neg) < 3:
            continue

        delta = cliffs_delta(x_pos, x_neg)
        deltas.append(delta)

        try:
            _, pval = mannwhitneyu(x_pos, x_neg, alternative="two-sided")
        except ValueError:
            pval = 1.0

        pvals.append(pval)

    if len(deltas) == 0:
        continue

    deltas = np.array(deltas)
    pvals = np.array(pvals)

    sign_consistency = np.mean(np.sign(deltas) == np.sign(np.median(deltas)))
    mean_abs_delta = np.mean(np.abs(deltas))
    median_abs_delta = np.median(np.abs(deltas))
    frac_significant = np.mean(pvals < 0.05)

    stability_score = mean_abs_delta * sign_consistency

    feature_rows.append({
        "feature": feat,
        "n_patients_used": len(deltas),
        "mean_delta": np.mean(deltas),
        "median_delta": np.median(deltas),
        "mean_abs_delta": mean_abs_delta,
        "median_abs_delta": median_abs_delta,
        "sign_consistency": sign_consistency,
        "fraction_significant": frac_significant,
        "stability_score": stability_score
    })

feature_rank_table = pd.DataFrame(feature_rows).sort_values(
    "stability_score", ascending=False
).reset_index(drop=True)

print(feature_rank_table.head(20))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

sns.histplot(feature_rank_table["stability_score"], bins=30, ax=axes[0])
axes[0].set_title("Distribution of stability scores")

top_show = feature_rank_table.head(20).copy()
sns.barplot(
    data=top_show,
    y="feature",
    x="stability_score",
    ax=axes[1]
)
axes[1].set_title("Top 20 stable features")

plt.tight_layout()
plt.show()

baseline_model = make_fast_model(
    n_components=min(10, X_debug.shape[1] - 1),
    random_state=RANDOM_STATE
)

baseline_summary = cross_validated_summary(
    X=X_debug,
    y=y_debug,
    groups=groups_debug,
    model=baseline_model
)

print("Baseline using all features")
print(baseline_summary)

result_rows = []

for top_k in TOP_K_LIST:
    selected_features = feature_rank_table["feature"].head(top_k).tolist()
    selected_idx = [feature_columns.index(f) for f in selected_features]

    X_sel = X_debug[:, selected_idx]

    n_components_local = min(10, X_sel.shape[1] - 1)
    if n_components_local < 2:
        n_components_local = None

    if n_components_local is None:
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                class_weight="balanced",
                solver="liblinear",
                max_iter=2000,
                random_state=RANDOM_STATE
            ))
        ])
    else:
        model = make_fast_model(
            n_components=n_components_local,
            random_state=RANDOM_STATE
        )

    summary = cross_validated_summary(
        X=X_sel,
        y=y_debug,
        groups=groups_debug,
        model=model
    )

    summary["top_k"] = top_k
    result_rows.append(summary)

feature_sweep_table = pd.DataFrame(result_rows)
print(feature_sweep_table.sort_values("balanced_accuracy", ascending=False))

plot_table = feature_sweep_table.copy()

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

sns.lineplot(data=plot_table, x="top_k", y="balanced_accuracy", marker="o", ax=axes[0])
axes[0].axhline(baseline_summary["balanced_accuracy"], linestyle="--")
axes[0].set_title("Balanced accuracy")

sns.lineplot(data=plot_table, x="top_k", y="f1_positive", marker="o", ax=axes[1])
axes[1].axhline(baseline_summary["f1_positive"], linestyle="--")
axes[1].set_title("F1 positive")

sns.lineplot(data=plot_table, x="top_k", y="specificity_negative", marker="o", ax=axes[2])
axes[2].axhline(baseline_summary["specificity_negative"], linestyle="--")
axes[2].set_title("Specificity negative")

plt.tight_layout()
plt.show()

pd.to_pickle(feature_rank_table, "data/feature_rank_table.pickle")