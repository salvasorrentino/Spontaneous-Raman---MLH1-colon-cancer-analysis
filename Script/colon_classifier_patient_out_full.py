import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import re
import json
import joblib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import optuna

from optuna.trial import TrialState

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from xgboost import XGBClassifier

from sklearn.model_selection import LeaveOneGroupOut, GroupKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    get_scorer,
    classification_report,
)


# ============================================================
# CONFIG
# ============================================================

MODEL_TYPE = "xgb"        # "svm" or "xgb"

RUN_OPTUNA = True         # First run: True. Later runs: False.
N_TRIALS = 70
RANDOM_STATE = 42
SCORING = "balanced_accuracy"

INNER_K = 3               # Inner GroupKFold for each outer fold
FINAL_INNER_K = 5         # Inner GroupKFold for final model tuning

# Parallelism
N_OPTUNA_JOBS = 4         # Parallel Optuna trials
XGB_N_JOBS = 2            # Threads per XGBoost model

SAVE_FOLD_MODELS = True
SAVE_FINAL_MODEL = True

TARGET_MAP = {
    "positive": 0,
    "negative": 1,
}

PATIENT_COL = "origin"
TARGET_COL = "target"
TOP_K_FEATURES = 300


# ============================================================
# OUTPUT PATHS
# ============================================================

ARTIFACT_DIR = Path("saved_models/lopo_patient_out")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

FOLD_MODEL_DIR = ARTIFACT_DIR / "fold_models"
FOLD_MODEL_DIR.mkdir(parents=True, exist_ok=True)

FINAL_MODEL_DIR = ARTIFACT_DIR / "final_model"
FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)

OUTER_PARAMS_PATH = ARTIFACT_DIR / "selected_params_by_lopo_fold.json"
FINAL_PARAMS_PATH = ARTIFACT_DIR / "selected_final_params.json"

OPTUNA_DB_PATH = ARTIFACT_DIR / "optuna_lopo_studies.db"
OPTUNA_STORAGE = f"sqlite:///{OPTUNA_DB_PATH.resolve().as_posix()}"

SCORES_PATH = ARTIFACT_DIR / "scores_lopo.csv"
PARAMS_TABLE_PATH = ARTIFACT_DIR / "best_params_lopo.csv"
PREDICTIONS_PATH = ARTIFACT_DIR / "predictions_lopo.csv"
PLOT_PATH = ARTIFACT_DIR / "lopo_performance.png"


# ============================================================
# UTILS
# ============================================================

def safe_name(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s))


def load_json(path):
    if path.exists():
        with open(path, "r") as f:
            return json.load(f)
    return {}


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def make_binary_target(series, target_map):
    if pd.api.types.is_numeric_dtype(series):
        values = series.astype(int)
    else:
        values = series.map(target_map)

    if values.isna().any():
        missing = series[values.isna()].unique()
        raise ValueError(f"Valori target non riconosciuti: {missing}")

    return values.astype(int)


def make_pipeline_model(model_type="svm", random_state=42):
    if model_type == "svm":
        pipe = Pipeline([
            ("scaler1", StandardScaler()),
            ("pca", PCA(svd_solver="randomized", random_state=random_state)),
            ("clf", SVC(
                kernel="rbf",
                class_weight="balanced",
                probability=False,
                cache_size=2048,
                random_state=random_state,
            )),
        ])

    elif model_type == "xgb":
        pipe = Pipeline([
            # You can remove StandardScaler for XGBoost if you want extra speed.
            ("scaler1", StandardScaler()),
            ("clf", XGBClassifier(
                random_state=random_state,
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=XGB_N_JOBS,
                verbosity=0,
            )),
        ])

    else:
        raise ValueError("model_type must be 'svm' or 'xgb'.")

    return pipe


def suggest_params(trial, model_type, n_features):
    params = {}

    max_pca = min(n_features - 1, 80)
    min_pca = min(10, max_pca)

    if model_type == "svm":
        if max_pca < 2:
            raise ValueError("Too few features for PCA.")

        params.update({
            "pca__n_components": trial.suggest_int(
                "pca__n_components",
                low=max(2, min_pca),
                high=max_pca,
                step=5,
            ),
            "clf__C": trial.suggest_float(
                "clf__C",
                1e-2,
                1e2,
                log=True,
            ),
            "clf__gamma": trial.suggest_float(
                "clf__gamma",
                1e-4,
                1e-1,
                log=True,
            ),
        })

    elif model_type == "xgb":
        params.update({
            "clf__n_estimators": trial.suggest_int(
                "clf__n_estimators",
                50,
                250,
                step=25,
            ),
            "clf__max_depth": trial.suggest_int(
                "clf__max_depth",
                2,
                6,
            ),
            "clf__learning_rate": trial.suggest_float(
                "clf__learning_rate",
                1e-3,
                3e-1,
                log=True,
            ),
            "clf__subsample": trial.suggest_float(
                "clf__subsample",
                0.7,
                1.0,
            ),
            "clf__colsample_bytree": trial.suggest_float(
                "clf__colsample_bytree",
                0.7,
                1.0,
            ),
            "clf__min_child_weight": trial.suggest_float(
                "clf__min_child_weight",
                1e-1,
                10.0,
                log=True,
            ),
            "clf__gamma": trial.suggest_float(
                "clf__gamma",
                0.0,
                5.0,
            ),
            "clf__reg_lambda": trial.suggest_float(
                "clf__reg_lambda",
                1e-2,
                20.0,
                log=True,
            ),
            "clf__reg_alpha": trial.suggest_float(
                "clf__reg_alpha",
                1e-3,
                10.0,
                log=True,
            ),
        })

    else:
        raise ValueError("model_type must be 'svm' or 'xgb'.")

    return params


def make_objective(
    X,
    y,
    groups,
    base_pipe,
    model_type,
    scoring="balanced_accuracy",
    inner_k=3,
    random_state=42,
):
    n_features = X.shape[1]
    n_groups = pd.Series(groups).nunique()
    n_splits_inner = min(inner_k, n_groups)

    if n_splits_inner < 2:
        raise ValueError("Too few patients in the training fold for inner tuning.")

    inner_cv = GroupKFold(n_splits=n_splits_inner)
    scorer = get_scorer(scoring)
    splits = list(inner_cv.split(X, y, groups))

    def objective(trial):
        params = suggest_params(
            trial,
            model_type=model_type,
            n_features=n_features,
        )

        fold_scores = []

        for step, (tr_idx, val_idx) in enumerate(splits):
            model = clone(base_pipe).set_params(**params)
            model.fit(X[tr_idx], y[tr_idx])

            score = scorer(model, X[val_idx], y[val_idx])
            fold_scores.append(score)

            running_mean = float(np.mean(fold_scores))
            trial.report(running_mean, step=step)

            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(fold_scores))

    return objective


def tune_or_load_params(
    study_key,
    X,
    y,
    groups,
    base_pipe,
    model_type,
    saved_params,
    params_path,
    seed,
    inner_k,
):
    """
    If RUN_OPTUNA = True:
        tune parameters unless already saved.

    If RUN_OPTUNA = False:
        load parameters from JSON and skip Optuna.
    """

    if study_key in saved_params:
        print(f"Loading saved params for: {study_key}")
        item = saved_params[study_key]
        return item["best_params"], item["best_score"]

    if not RUN_OPTUNA:
        raise FileNotFoundError(
            f"No saved parameters found for {study_key}. "
            f"Run once with RUN_OPTUNA = True."
        )

    print(f"Tuning params for: {study_key}")

    study = optuna.create_study(
        direction="maximize",
        study_name=study_key,
        storage=OPTUNA_STORAGE,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=8,
            n_warmup_steps=1,
        ),
    )

    finished_trials = [
        t for t in study.trials
        if t.state in [TrialState.COMPLETE, TrialState.PRUNED]
    ]

    remaining_trials = max(0, N_TRIALS - len(finished_trials))

    if remaining_trials > 0:
        objective = make_objective(
            X=X,
            y=y,
            groups=groups,
            base_pipe=base_pipe,
            model_type=model_type,
            scoring=SCORING,
            inner_k=inner_k,
            random_state=seed,
        )

        study.optimize(
            objective,
            n_trials=remaining_trials,
            n_jobs=N_OPTUNA_JOBS,
            show_progress_bar=True,
            gc_after_trial=True,
        )

    completed_trials = [
        t for t in study.trials
        if t.state == TrialState.COMPLETE
    ]

    if len(completed_trials) == 0:
        raise RuntimeError(f"No completed Optuna trials for {study_key}.")

    best_params = study.best_params
    best_score = float(study.best_value)

    saved_params[study_key] = {
        "best_params": best_params,
        "best_score": best_score,
        "model_type": MODEL_TYPE,
        "scoring": SCORING,
        "n_trials": N_TRIALS,
        "inner_k": inner_k,
    }

    save_json(saved_params, params_path)

    return best_params, best_score


def predict_and_score(model, X_test, y_test):
    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    else:
        y_score = model.decision_function(X_test)

    try:
        auc = roc_auc_score(y_test, y_score)
    except ValueError:
        auc = np.nan

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": auc,
    }

    return y_pred, y_score, metrics


# ============================================================
# LOAD DATA
# ============================================================

feature_rank_table = pd.read_pickle("data/feature_rank_table.pickle")
df_model = pd.read_pickle("data/dtf_all_classifier.pickle")

df_model.columns = df_model.columns.astype(str)
df_model = df_model.loc[:, ~df_model.columns.duplicated()]

selected_features = (
    feature_rank_table["feature"]
    .head(TOP_K_FEATURES)
    .astype(str)
    .tolist()
)

missing_features = [f for f in selected_features if f not in df_model.columns]

if len(missing_features) > 0:
    raise ValueError(f"Feature mancanti in df_model: {missing_features[:10]}")

df_xgb = df_model.copy()

X_all = df_xgb[selected_features].to_numpy(dtype=np.float32)
y_all = make_binary_target(df_xgb[TARGET_COL], TARGET_MAP).to_numpy()
groups_all = df_xgb[PATIENT_COL].astype(str).to_numpy()

print("Shape X:", X_all.shape)

print("\nClass counts:")
print(pd.Series(y_all).value_counts())

print("\nPatients:")
print(pd.Series(groups_all).value_counts())


# ============================================================
# LOAD SAVED PARAMS
# ============================================================

saved_outer_params = load_json(OUTER_PARAMS_PATH)
saved_final_params = load_json(FINAL_PARAMS_PATH)


# ============================================================
# OUTER LEAVE-ONE-PATIENT-OUT
# ============================================================

pipe = make_pipeline_model(MODEL_TYPE, random_state=RANDOM_STATE)
logo = LeaveOneGroupOut()

outer_scores = []
outer_best_params = []
outer_predictions = []

n_outer_folds = pd.Series(groups_all).nunique()

for fold_idx, (train_idx, test_idx) in enumerate(
    logo.split(X_all, y_all, groups=groups_all),
    start=1,
):
    test_patient = str(groups_all[test_idx][0])

    print("=" * 70)
    print(f"Outer fold {fold_idx}/{n_outer_folds} | Test patient: {test_patient}")

    X_train = X_all[train_idx]
    X_test = X_all[test_idx]

    y_train = y_all[train_idx]
    y_test = y_all[test_idx]

    groups_train = groups_all[train_idx]

    fold_key = f"fold_{fold_idx:03d}__test_{safe_name(test_patient)}"

    base_pipe = make_pipeline_model(
        MODEL_TYPE,
        random_state=RANDOM_STATE + fold_idx,
    )

    best_params, best_score_inner = tune_or_load_params(
        study_key=fold_key,
        X=X_train,
        y=y_train,
        groups=groups_train,
        base_pipe=base_pipe,
        model_type=MODEL_TYPE,
        saved_params=saved_outer_params,
        params_path=OUTER_PARAMS_PATH,
        seed=RANDOM_STATE + fold_idx,
        inner_k=INNER_K,
    )

    best_model = clone(base_pipe).set_params(**best_params)
    best_model.fit(X_train, y_train)

    y_pred, y_score, metrics = predict_and_score(
        best_model,
        X_test,
        y_test,
    )

    model_path = None

    if SAVE_FOLD_MODELS:
        model_path = FOLD_MODEL_DIR / f"{fold_key}.joblib"

        joblib.dump(
            {
                "model": best_model,
                "fold": fold_idx,
                "test_patient": test_patient,
                "model_type": MODEL_TYPE,
                "selected_features": selected_features,
                "target_map": TARGET_MAP,
                "best_params": best_params,
                "inner_best_score": best_score_inner,
                "train_position_indices": train_idx.tolist(),
                "test_position_indices": test_idx.tolist(),
                "train_original_indices": df_xgb.index[train_idx].tolist(),
                "test_original_indices": df_xgb.index[test_idx].tolist(),
                "metrics": metrics,
            },
            model_path,
        )

    outer_scores.append({
        "fold": fold_idx,
        "test_patient": test_patient,
        "n_train_cells": len(train_idx),
        "n_test_cells": len(test_idx),
        "inner_best_score": best_score_inner,
        "accuracy": metrics["accuracy"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "f1": metrics["f1"],
        "roc_auc": metrics["roc_auc"],
        "model_path": str(model_path) if model_path is not None else None,
    })

    outer_best_params.append({
        "fold": fold_idx,
        "test_patient": test_patient,
        "inner_best_score": best_score_inner,
        **best_params,
    })

    fold_pred_df = pd.DataFrame({
        "position_index": test_idx,
        "original_index": df_xgb.index[test_idx],
        "origin": groups_all[test_idx],
        "y_true": y_test,
        "y_pred": y_pred,
        "y_score": y_score,
    })

    outer_predictions.append(fold_pred_df)

    print("Best params:", best_params)
    print(f"Inner best {SCORING}: {best_score_inner:.4f}")
    print(f"Outer accuracy: {metrics['accuracy']:.4f}")
    print(f"Outer balanced accuracy: {metrics['balanced_accuracy']:.4f}")
    print(f"Outer f1: {metrics['f1']:.4f}")

    if np.isfinite(metrics["roc_auc"]):
        print(f"Outer roc_auc: {metrics['roc_auc']:.4f}")
    else:
        print("Outer roc_auc: NaN")


# ============================================================
# COLLECT OUTER RESULTS
# ============================================================

scores_df = pd.DataFrame(outer_scores)
best_params_df = pd.DataFrame(outer_best_params)

if len(outer_predictions) == 0:
    raise RuntimeError("No outer predictions were generated.")

predictions_df = pd.concat(outer_predictions, axis=0, ignore_index=True)

scores_df.to_csv(SCORES_PATH, index=False)
best_params_df.to_csv(PARAMS_TABLE_PATH, index=False)
predictions_df.to_csv(PREDICTIONS_PATH, index=False)

scores_df.to_pickle(ARTIFACT_DIR / "scores_lopo.pickle", index=False)
best_params_df.to_pickle( ARTIFACT_DIR / "best_params_lopo.pickle", index=False)
predictions_df.to_pickle(ARTIFACT_DIR / "predictions_lopo.pickle", index=False)


print("\nScores by outer fold:")
print(scores_df)

print("\nMean metrics across outer folds:")
print(scores_df[["accuracy", "balanced_accuracy", "f1", "roc_auc"]].mean())

print("\nStandard deviation across outer folds:")
print(scores_df[["accuracy", "balanced_accuracy", "f1", "roc_auc"]].std())


# ============================================================
# GLOBAL OUT-OF-FOLD PERFORMANCE
# ============================================================

global_acc = accuracy_score(
    predictions_df["y_true"],
    predictions_df["y_pred"],
)

global_bacc = balanced_accuracy_score(
    predictions_df["y_true"],
    predictions_df["y_pred"],
)

global_f1 = f1_score(
    predictions_df["y_true"],
    predictions_df["y_pred"],
    zero_division=0,
)

try:
    global_auc = roc_auc_score(
        predictions_df["y_true"],
        predictions_df["y_score"],
    )
except ValueError:
    global_auc = np.nan

print("\nGlobal out-of-fold performance")
print(f"Accuracy:           {global_acc:.4f}")
print(f"Balanced accuracy:  {global_bacc:.4f}")
print(f"F1 score:           {global_f1:.4f}")

if np.isfinite(global_auc):
    print(f"ROC AUC:            {global_auc:.4f}")
else:
    print("ROC AUC:            NaN")

print("\nConfusion matrix:")
print(confusion_matrix(predictions_df["y_true"], predictions_df["y_pred"]))

print("\nClassification report:")
print(classification_report(
    predictions_df["y_true"],
    predictions_df["y_pred"],
    digits=4,
))


# ============================================================
# PLOT OUTER FOLD PERFORMANCE
# ============================================================

fig, ax = plt.subplots(1, 1, figsize=(10, 4))

ax.plot(
    scores_df["fold"],
    scores_df["balanced_accuracy"],
    marker="o",
    label="Balanced accuracy",
)

ax.plot(
    scores_df["fold"],
    scores_df["accuracy"],
    marker="s",
    label="Accuracy",
)

ax.plot(
    scores_df["fold"],
    scores_df["f1"],
    marker="^",
    label="F1",
)

ax.set_xlabel("Outer fold")
ax.set_ylabel("Score")
ax.set_title(f"Leave-One-Patient-Out performance ({MODEL_TYPE.upper()})")
ax.set_xticks(scores_df["fold"])
ax.set_ylim(0, 1)
ax.grid(alpha=0.3)
ax.legend()

plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=300)
plt.show()


# ============================================================
# FINAL MODEL ON ALL DATA
# ============================================================

if SAVE_FINAL_MODEL:
    print("\n" + "=" * 70)
    print("Training final model on all data")

    final_key = "final_model_all_data"

    final_base_pipe = make_pipeline_model(
        MODEL_TYPE,
        random_state=999,
    )

    final_params, final_best_score = tune_or_load_params(
        study_key=final_key,
        X=X_all,
        y=y_all,
        groups=groups_all,
        base_pipe=final_base_pipe,
        model_type=MODEL_TYPE,
        saved_params=saved_final_params,
        params_path=FINAL_PARAMS_PATH,
        seed=999,
        inner_k=min(FINAL_INNER_K, pd.Series(groups_all).nunique()),
    )

    final_model = clone(final_base_pipe).set_params(**final_params)
    final_model.fit(X_all, y_all)

    final_model_path = FINAL_MODEL_DIR / "final_model_all_data.joblib"

    joblib.dump(
        {
            "model": final_model,
            "model_type": MODEL_TYPE,
            "selected_features": selected_features,
            "target_map": TARGET_MAP,
            "final_params": final_params,
            "final_inner_cv_score": final_best_score,
            "scoring": SCORING,
            "training_position_indices": np.arange(len(y_all)).tolist(),
            "training_original_indices": df_xgb.index.tolist(),
            "note": (
                "Final model trained on all available data. "
                "Use leave-one-patient-out results for performance reporting."
            ),
        },
        final_model_path,
    )

    saved_final_params[final_key]["final_model_path"] = str(final_model_path)
    save_json(saved_final_params, FINAL_PARAMS_PATH)

    print("Final best params:")
    print(final_params)

    print(f"\nFinal best inner-CV {SCORING}:")
    print(final_best_score)

    print(f"\nSaved final model to:")
    print(final_model_path)


# ============================================================
# SAVED OUTPUTS
# ============================================================

print("\nSaved outputs:")
print(f"Outer scores:       {SCORES_PATH}")
print(f"Outer predictions:  {PREDICTIONS_PATH}")
print(f"Outer params table: {PARAMS_TABLE_PATH}")
print(f"Outer params JSON:  {OUTER_PARAMS_PATH}")
print(f"Final params JSON:  {FINAL_PARAMS_PATH}")
print(f"Optuna database:    {OPTUNA_DB_PATH}")
print(f"Fold models:        {FOLD_MODEL_DIR}")
print(f"Final model:        {FINAL_MODEL_DIR}")
print(f"Plot:               {PLOT_PATH}")