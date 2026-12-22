import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    accuracy_score
)

sns.set(style="whitegrid", context="notebook")

PATIENT_COL = "origin"
TARGET_COL = "target"
TARGET_MAP = {"positive": 0, "negative": 1}
RANDOM_STATE = 42

# Parameters for a quick debugging run
MAX_CELLS_PER_CLASS_PER_PATIENT = 1000
N_PERMUTATIONS = 50
N_COMPONENTS = 10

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
        raise ValueError(f"Valori target non riconosciuti: {missing}")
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


def specificity_score(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return tn / (tn + fp) if (tn + fp) > 0 else np.nan


def cross_validated_predictions(X, y, groups, model):
    logo = LeaveOneGroupOut()

    y_pred_all = np.zeros_like(y)
    y_score_all = np.zeros(len(y), dtype=float)

    fold_rows = []

    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y, groups=groups), start=1):
        patient = groups[test_idx][0]

        local_model = clone(model)
        local_model.fit(X[train_idx], y[train_idx])

        y_pred = local_model.predict(X[test_idx])

        if hasattr(local_model, "decision_function"):
            y_score = local_model.decision_function(X[test_idx])
        else:
            y_score = local_model.predict_proba(X[test_idx])[:, 1]

        y_pred_all[test_idx] = y_pred
        y_score_all[test_idx] = y_score

        fold_rows.append({
            "fold": fold_idx,
            "patient": patient,
            "n_cells": len(test_idx),
            "balanced_accuracy": balanced_accuracy_score(y[test_idx], y_pred),
            "f1_positive": f1_score(y[test_idx], y_pred, zero_division=0),
            "specificity_negative": specificity_score(y[test_idx], y_pred)
        })

    fold_table = pd.DataFrame(fold_rows)

    return y_pred_all, y_score_all, fold_table


def summarize_metrics(y_true, y_pred, y_score):
    summary = {
        'accuracy': accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1_positive": f1_score(y_true, y_pred, zero_division=0),
        "specificity_negative": specificity_score(y_true, y_pred),
    }

    try:
        summary["roc_auc"] = roc_auc_score(y_true, y_score)
    except ValueError:
        summary["roc_auc"] = np.nan

    return summary


def permute_labels_within_patients(y, groups, random_state=None):
    rng = np.random.default_rng(random_state)
    y_perm = y.copy()

    for patient in np.unique(groups):
        idx = np.where(groups == patient)[0]
        y_perm[idx] = rng.permutation(y[idx])

    return y_perm

# Usa df_model già presente nel tuo notebook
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

print("Numero cellule nel debug set:", len(debug_dataframe))
print("Numero feature:", X_debug.shape[1])
print("Numero pazienti:", pd.Series(groups_debug).nunique())
print(debug_dataframe.groupby([PATIENT_COL, TARGET_COL]).size().head(40))

fast_model = make_fast_model(
    n_components=min(N_COMPONENTS, X_debug.shape[1] - 1),
    random_state=RANDOM_STATE
)

y_pred_obs, y_score_obs, fold_table_obs = cross_validated_predictions(
    X=X_debug,
    y=y_debug,
    groups=groups_debug,
    model=fast_model
)

observed_summary = summarize_metrics(y_debug, y_pred_obs, y_score_obs)

print("Performance osservata")
for key, value in observed_summary.items():
    print(f"{key}: {value:.4f}")

permutation_rows = []

for perm_idx in range(N_PERMUTATIONS):
    y_perm = permute_labels_within_patients(
        y=y_debug,
        groups=groups_debug,
        random_state=RANDOM_STATE + perm_idx
    )

    y_pred_perm, y_score_perm, _ = cross_validated_predictions(
        X=X_debug,
        y=y_perm,
        groups=groups_debug,
        model=fast_model
    )

    perm_summary = summarize_metrics(y_perm, y_pred_perm, y_score_perm)
    perm_summary["permutation"] = perm_idx + 1
    permutation_rows.append(perm_summary)

permutation_table = pd.DataFrame(permutation_rows)
print(permutation_table)

observed_bacc = observed_summary["balanced_accuracy"]
observed_f1 = observed_summary["f1_positive"]
observed_spec = observed_summary["specificity_negative"]
observed_auc = observed_summary["roc_auc"]
observed_acc = observed_summary["accuracy"]


p_value_bacc = (1 + np.sum(permutation_table["balanced_accuracy"] >= observed_bacc)) / (1 + len(permutation_table))
p_value_f1 = (1 + np.sum(permutation_table["f1_positive"] >= observed_f1)) / (1 + len(permutation_table))
p_value_spec = (1 + np.sum(permutation_table["specificity_negative"] >= observed_spec)) / (1 + len(permutation_table))
p_value_acc = (1 + np.sum(permutation_table["accuracy"] >= observed_acc)) / (1 + len(permutation_table))
p_value_roc = (1 + np.sum(permutation_table["roc_auc"] >= observed_auc)) / (1 + len(permutation_table))

print(f"p-value balanced accuracy: {p_value_bacc:.4f}")
print(f"p-value f1 positivo: {p_value_f1:.4f}")
print(f"p-value specificità negativa: {p_value_spec:.4f}")
print(f"p-value roc-auc: {p_value_roc:.4f}")
print(f"p-value accuracy: {p_value_acc:.4f}")


fig, axes = plt.subplots(2, 2, figsize=(15, 8))

sns.histplot(permutation_table["balanced_accuracy"], bins=10, ax=axes[0, 0])
axes[0, 0].axvline(observed_bacc, linestyle="--")
axes[0, 0].set_title("Balanced accuracy")

sns.histplot(permutation_table["f1_positive"], bins=10, ax=axes[0, 1])
axes[0, 1].axvline(observed_f1, linestyle="--")
axes[0, 1].set_title("F1 score")

sns.histplot(permutation_table["specificity_negative"], bins=10, ax=axes[1, 0])
axes[1, 0].axvline(observed_spec, linestyle="--")
axes[1, 0].set_title("Specificity negative")

sns.histplot(permutation_table["accuracy"], bins=10, ax=axes[1, 1])
axes[1, 1].axvline(observed_acc, linestyle="--")
axes[1, 1].set_title("accuracy")

plt.tight_layout()
plt.show()

fig, axes2 = plt.subplots(1, 1, figsize=(8, 4))

sns.histplot(permutation_table["roc_auc"], bins=10, ax=axes2)
axes2.axvline(observed_auc, linestyle="--")
axes2.set_title("roc_auc")

plt.tight_layout()
plt.show()
