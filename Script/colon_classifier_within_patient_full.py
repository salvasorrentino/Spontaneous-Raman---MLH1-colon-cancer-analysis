import os

# Keep before numpy / sklearn / xgboost imports
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import re
import json
import joblib
from pathlib import Path

import numpy as np
import pandas as pd
import optuna

from optuna.trial import TrialState

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    get_scorer,
)

from xgboost import XGBClassifier


# ============================================================
# SETTINGS
# ============================================================

MODEL_TYPE = "xgb"          # "xgb" or "svm"

RUN_OPTUNA = True
FORCE_RETUNE = False

N_TRIALS = 100
RANDOM_STATE = 42
SCORING = "balanced_accuracy"

# Nested within-patient cross-validation
OUTER_K = 4
INNER_K = 3

TARGET_MAP = {
    "positive": 0,          # MLH1-retained
    "negative": 1,          # MLH1-loss
}

PATIENT_COL = "origin"
TARGET_COL = "target"

# Same number of features used in LOPO
TOP_K_FEATURES = 300

SAVE_FOLD_MODELS = True
SAVE_FINAL_MODELS = True
SAVE_SPLITS = True


# ============================================================
# PARALLELISM
# ============================================================

CPU_COUNT = os.cpu_count() or 1
N_OPTUNA_JOBS = min(4, max(1, CPU_COUNT // 3))
XGB_N_JOBS = max(1, (CPU_COUNT - 1) // N_OPTUNA_JOBS)

print("CPU_COUNT:", CPU_COUNT)
print("N_OPTUNA_JOBS:", N_OPTUNA_JOBS)
print("XGB_N_JOBS:", XGB_N_JOBS)
print("Approx active XGBoost threads:", N_OPTUNA_JOBS * XGB_N_JOBS)


# ============================================================
# OUTPUT PATHS
# ============================================================

# New directory: do not reuse old N=17 Optuna studies / params
MODEL_DIR = Path("saved_models/intra_patient_cv_N15")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

FOLD_MODEL_DIR = MODEL_DIR / "fold_models"
FOLD_MODEL_DIR.mkdir(parents=True, exist_ok=True)

FINAL_MODEL_DIR = MODEL_DIR / "final_models"
FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)

FOLD_PARAMS_PATH = MODEL_DIR / "selected_params_by_patient_fold.json"
FINAL_PARAMS_PATH = MODEL_DIR / "selected_final_params_by_patient.json"
FOLD_SPLITS_PATH = MODEL_DIR / "splits_by_patient_fold.json"

OPTUNA_DB_PATH = MODEL_DIR / "optuna_studies.db"
OPTUNA_STORAGE = f"sqlite:///{OPTUNA_DB_PATH.resolve().as_posix()}"

SCORES_PATH = MODEL_DIR / "scores_by_patient_fold.csv"
PREDICTIONS_PATH = MODEL_DIR / "predictions_within_patient_oof.csv"
BEST_PARAMS_TABLE_PATH = MODEL_DIR / "best_params_by_patient_fold.csv"

# Main patient-level results for Figure 3 / Table 2
PATIENT_SUMMARY_PATH = MODEL_DIR / "summary_by_patient.csv"
OVERALL_SUMMARY_PATH = MODEL_DIR / "summary_overall.csv"

SELECTED_FEATURES_PATH = MODEL_DIR / "selected_features.csv"
PATIENT_CLASS_COUNTS_PATH = MODEL_DIR / "patient_class_counts.csv"


# ============================================================
# UTILITY FUNCTIONS
# ============================================================

def safe_name(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s))


def load_json(path):
    path = Path(path)
    if path.exists():
        with open(path, "r") as f:
            return json.load(f)
    return {}


def save_json(obj, path):
    """Atomic JSON save to reduce corruption risk."""
    path = Path(path)
    tmp_path = path.with_suffix(path.suffix + ".tmp")

    with open(tmp_path, "w") as f:
        json.dump(obj, f, indent=2)

    tmp_path.replace(path)


def make_y(series):
    """Convert retained/loss labels into 0/1."""
    if pd.api.types.is_numeric_dtype(series):
        y = series.astype(int)
    else:
        y = series.map(TARGET_MAP)

    if y.isna().any():
        missing = series[y.isna()].unique()
        raise ValueError(f"Target non riconosciuti: {missing}")

    return y.astype(int).to_numpy()


# ============================================================
# MODEL
# ============================================================

def make_pipe(model_type, random_state=42):
    """Same model structure used in the LOPO analysis."""

    if model_type == "svm":
        return Pipeline([
            ("scaler1", StandardScaler()),
            ("pca", PCA(
                svd_solver="randomized",
                random_state=random_state
            )),
            ("clf", SVC(
                kernel="rbf",
                class_weight="balanced",
                probability=False,
                cache_size=2048,
                random_state=random_state,
            )),
        ])

    elif model_type == "xgb":
        # Same XGBoost pipeline as LOPO.
        return Pipeline([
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
        raise ValueError("model_type must be 'xgb' or 'svm'.")


# ============================================================
# OPTUNA
# ============================================================

def suggest_params(trial, model_type, n_features):
    """Same hyperparameter space used in the LOPO analysis."""

    if model_type == "svm":
        max_pca = min(n_features - 1, 80)

        if max_pca < 2:
            raise ValueError("Too few features for PCA.")

        return {
            "pca__n_components": trial.suggest_int(
                "pca__n_components", low=2, high=max_pca, step=5
            ),
            "clf__C": trial.suggest_float(
                "clf__C", 1e-2, 1e2, log=True
            ),
            "clf__gamma": trial.suggest_float(
                "clf__gamma", 1e-4, 1e-1, log=True
            ),
        }

    elif model_type == "xgb":
        return {
            "clf__n_estimators": trial.suggest_int(
                "clf__n_estimators", 50, 250, step=25
            ),
            "clf__max_depth": trial.suggest_int(
                "clf__max_depth", 2, 6
            ),
            "clf__learning_rate": trial.suggest_float(
                "clf__learning_rate", 1e-3, 3e-1, log=True
            ),
            "clf__subsample": trial.suggest_float(
                "clf__subsample", 0.7, 1.0
            ),
            "clf__colsample_bytree": trial.suggest_float(
                "clf__colsample_bytree", 0.7, 1.0
            ),
            "clf__min_child_weight": trial.suggest_float(
                "clf__min_child_weight", 1e-1, 10.0, log=True
            ),
            "clf__gamma": trial.suggest_float(
                "clf__gamma", 0.0, 5.0
            ),
            "clf__reg_lambda": trial.suggest_float(
                "clf__reg_lambda", 1e-2, 20.0, log=True
            ),
            "clf__reg_alpha": trial.suggest_float(
                "clf__reg_alpha", 1e-3, 10.0, log=True
            ),
        }

    else:
        raise ValueError("model_type must be 'xgb' or 'svm'.")


def make_objective(X, y, base_pipe, model_type, inner_k=3, random_state=42):
    """Inner StratifiedKFold used only for hyperparameter tuning."""

    min_class_count = np.bincount(y).min()
    n_splits = min(inner_k, min_class_count)

    if n_splits < 2:
        raise ValueError("Too few cells per class in the training set.")

    inner_cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    scorer = get_scorer(SCORING)
    splits = list(inner_cv.split(X, y))

    def objective(trial):
        params = suggest_params(trial, model_type, X.shape[1])
        scores = []

        for step, (tr_idx, val_idx) in enumerate(splits):
            model = clone(base_pipe).set_params(**params)
            model.fit(X[tr_idx], y[tr_idx])

            score = scorer(model, X[val_idx], y[val_idx])
            scores.append(score)

            trial.report(float(np.mean(scores)), step)

            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(scores))

    return objective


def get_or_tune_params(
    patient,
    fold_idx,
    X_train,
    y_train,
    base_pipe,
    p_idx,
    saved_fold_params,
):
    """Load saved parameters or start/resume the Optuna study."""

    patient_key = str(patient)
    fold_key = str(fold_idx)

    if (
        patient_key in saved_fold_params
        and fold_key in saved_fold_params[patient_key]
        and not FORCE_RETUNE
    ):
        print(f"Loading saved params for patient {patient}, fold {fold_idx}")

        item = saved_fold_params[patient_key][fold_key]

        if item.get("model_type") != MODEL_TYPE:
            raise ValueError(
                f"Saved params use MODEL_TYPE={item.get('model_type')}, "
                f"current MODEL_TYPE={MODEL_TYPE}."
            )

        return item["best_params"], item.get("inner_best_score", np.nan)

    if not RUN_OPTUNA:
        raise FileNotFoundError(
            f"No saved parameters for patient {patient}, fold {fold_idx}. "
            f"Run once with RUN_OPTUNA=True."
        )

    study_name = f"patient_{safe_name(patient)}__fold_{fold_idx:02d}"
    seed = RANDOM_STATE + 1000 * p_idx + fold_idx

    print(f"Tuning/resuming Optuna study: {study_name}")

    study = optuna.create_study(
        direction="maximize",
        study_name=study_name,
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

    print(
        f"{len(finished_trials)} finished trials, "
        f"{remaining_trials} remaining."
    )

    if remaining_trials > 0:
        objective = make_objective(
            X_train,
            y_train,
            base_pipe,
            model_type=MODEL_TYPE,
            inner_k=INNER_K,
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

    if not completed_trials:
        raise RuntimeError(f"No completed Optuna trials for {study_name}.")

    best_params = study.best_params
    inner_best_score = float(study.best_value)

    saved_fold_params.setdefault(patient_key, {})

    saved_fold_params[patient_key][fold_key] = {
        "best_params": best_params,
        "inner_best_score": inner_best_score,
        "model_type": MODEL_TYPE,
        "scoring": SCORING,
        "n_trials": N_TRIALS,
        "outer_k": OUTER_K,
        "inner_k": INNER_K,
        "top_k_features": TOP_K_FEATURES,
        "random_state": RANDOM_STATE,
        "study_name": study_name,
    }

    save_json(saved_fold_params, FOLD_PARAMS_PATH)

    return best_params, inner_best_score


# ============================================================
# OUTER WITHIN-PATIENT SPLITS
# ============================================================

def build_or_load_patient_splits(patient, X, y, original_index, saved_splits):
    """
    Create/reload exact outer StratifiedKFold splits for one patient.
    """

    patient_key = str(patient)

    if patient_key in saved_splits and not FORCE_RETUNE:
        print(f"Loading saved splits for patient {patient}")

        index_to_pos = {
            idx: pos
            for pos, idx in enumerate(original_index)
        }

        splits = []

        for fold_key in sorted(
            saved_splits[patient_key].keys(),
            key=lambda x: int(x)
        ):
            item = saved_splits[patient_key][fold_key]

            train_idx = np.array([
                index_to_pos[idx]
                for idx in item["train_indices"]
            ], dtype=int)

            test_idx = np.array([
                index_to_pos[idx]
                for idx in item["test_indices"]
            ], dtype=int)

            splits.append((int(fold_key), train_idx, test_idx))

        return splits

    unique_classes = np.unique(y)
    class_counts = np.bincount(y)

    if len(unique_classes) < 2 or class_counts.min() < 2:
        return []

    outer_k = min(OUTER_K, class_counts.min())

    if outer_k < 2:
        return []

    outer_cv = StratifiedKFold(
        n_splits=outer_k,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    splits = []
    saved_splits.setdefault(patient_key, {})

    for fold_idx, (train_idx, test_idx) in enumerate(
        outer_cv.split(X, y),
        start=1
    ):
        train_original_indices = [original_index[i] for i in train_idx]
        test_original_indices = [original_index[i] for i in test_idx]

        saved_splits[patient_key][str(fold_idx)] = {
            "train_indices": train_original_indices,
            "test_indices": test_original_indices,
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
        }

        splits.append((fold_idx, train_idx, test_idx))

    if SAVE_SPLITS:
        save_json(saved_splits, FOLD_SPLITS_PATH)

    return splits


# ============================================================
# METRICS
# ============================================================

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


def calculate_complete_metrics(y_true, y_pred, y_score):
    """
    Complete metrics used for the final OOF patient-level summary.
    Class 1 = MLH1-loss.
    """

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan

    try:
        auc = roc_auc_score(y_true, y_score)
    except ValueError:
        auc = np.nan

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "roc_auc": auc,
        "sensitivity_loss": sensitivity,
        "specificity_retained": specificity,
        "precision_loss": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall_loss": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1_loss": f1_score(
            y_true, y_pred, zero_division=0
        ),
    }


# ============================================================
# FINAL MODEL PER PATIENT
# ============================================================

def choose_final_params(patient, patient_fold_rows):
    """
    Select the hyperparameters from the outer fold with the
    highest inner-CV score.

    Final patient model is not used for reported performance.
    """

    valid_rows = [
        r for r in patient_fold_rows
        if pd.notna(r["inner_best_score"])
    ]

    if not valid_rows:
        raise ValueError(f"No valid fold parameters for patient {patient}.")

    best_row = max(
        valid_rows,
        key=lambda r: r["inner_best_score"]
    )

    return best_row["best_params"], {
        "selected_from_fold": int(best_row["fold"]),
        "selection_rule": "best_inner_cross_validation_score",
        "inner_best_score": float(best_row["inner_best_score"]),
    }


# ============================================================
# LOAD DATA
# ============================================================

feature_rank_table = pd.read_pickle("data/feature_rank_table.pickle")
df = pd.read_pickle("data/dtf_all_classifier.pickle")

df.columns = df.columns.astype(str)
df = df.loc[:, ~df.columns.duplicated()]

selected_features = (
    feature_rank_table["feature"]
    .head(TOP_K_FEATURES)
    .astype(str)
    .tolist()
)

missing = [
    f for f in selected_features
    if f not in df.columns
]

if missing:
    raise ValueError(f"Feature mancanti: {missing[:10]}")


# ============================================================
# SAVE DATASET / FEATURE INFORMATION
# ============================================================

pd.DataFrame({
    "rank": np.arange(1, len(selected_features) + 1),
    "feature": selected_features,
}).to_csv(
    SELECTED_FEATURES_PATH,
    index=False
)

patient_class_counts = (
    df.groupby([PATIENT_COL, TARGET_COL])
    .size()
    .unstack(fill_value=0)
    .reset_index()
)

patient_class_counts.to_csv(
    PATIENT_CLASS_COUNTS_PATH,
    index=False
)


print("Dataset shape:", df.shape)
print("Number of selected features:", len(selected_features))

print("\nClass counts:")
print(df[TARGET_COL].value_counts())

print("\nPatients:")
print(df[PATIENT_COL].astype(str).value_counts())


# ============================================================
# LOAD SAVED METADATA
# ============================================================

saved_fold_params = load_json(FOLD_PARAMS_PATH)
saved_final_params = load_json(FINAL_PARAMS_PATH)
saved_splits = load_json(FOLD_SPLITS_PATH)


# ============================================================
# MAIN LOOP
# ============================================================

all_scores = []
all_preds = []
all_params = []

patients = sorted(
    df[PATIENT_COL]
    .astype(str)
    .unique()
)

for p_idx, patient in enumerate(patients, start=1):

    print("\n" + "=" * 80)
    print(f"Patient {p_idx}/{len(patients)}: {patient}")

    d = df[
        df[PATIENT_COL].astype(str) == patient
    ].copy()

    X = d[selected_features].to_numpy(np.float32)
    y = make_y(d[TARGET_COL])
    original_index = d.index.tolist()

    unique_classes = np.unique(y)
    class_counts = np.bincount(y)

    if len(unique_classes) < 2 or class_counts.min() < 2:
        print(f"Skip {patient}: too few cells or only one class.")
        continue

    patient_splits = build_or_load_patient_splits(
        patient=patient,
        X=X,
        y=y,
        original_index=original_index,
        saved_splits=saved_splits,
    )

    if not patient_splits:
        print(f"Skip {patient}: unable to perform StratifiedKFold.")
        continue

    print(f"Using {len(patient_splits)} outer folds.")

    patient_fold_rows = []

    # ========================================================
    # OUTER WITHIN-PATIENT CV
    # ========================================================

    for fold_idx, train_idx, test_idx in patient_splits:

        print("-" * 80)
        print(
            f"Patient {patient} | "
            f"Fold {fold_idx}/{len(patient_splits)}"
        )

        X_train = X[train_idx]
        X_test = X[test_idx]

        y_train = y[train_idx]
        y_test = y[test_idx]

        if np.bincount(y_train).min() < 2:
            print(
                f"Skip fold {fold_idx}: "
                f"too few training cells in one class."
            )
            continue

        seed = RANDOM_STATE + 1000 * p_idx + fold_idx

        n_neg = np.sum(y_train == 0)  # retained
        n_pos = np.sum(y_train == 1)  # loss

        scale_pos_weight = n_neg / n_pos

        base_pipe = make_pipe(
            MODEL_TYPE,
            random_state=seed,
        )

        best_params, inner_best_score = get_or_tune_params(
            patient=patient,
            fold_idx=fold_idx,
            X_train=X_train,
            y_train=y_train,
            base_pipe=base_pipe,
            p_idx=p_idx,
            saved_fold_params=saved_fold_params,
        )

        print(f"scale_pos_weight: {scale_pos_weight:.3f}")

        # Train using all outer-training cells
        model = clone(base_pipe).set_params(**best_params, clf__scale_pos_weight=scale_pos_weight)
        model.fit(X_train, y_train)

        # Predict completely held-out outer fold
        y_pred, y_score, metrics = predict_and_score(
            model,
            X_test,
            y_test,
        )

        # ----------------------------------------------------
        # Save fold model
        # ----------------------------------------------------

        model_path = None

        if SAVE_FOLD_MODELS:
            model_path = (
                FOLD_MODEL_DIR
                / f"{safe_name(patient)}__fold_{fold_idx:02d}.joblib"
            )

            joblib.dump(
                {
                    "model": model,
                    "patient": patient,
                    "fold": int(fold_idx),
                    "model_type": MODEL_TYPE,
                    "selected_features": selected_features,
                    "target_map": TARGET_MAP,
                    "best_params": best_params,
                    "inner_best_score": inner_best_score,
                    "scoring": SCORING,
                    "train_position_indices": train_idx.tolist(),
                    "test_position_indices": test_idx.tolist(),
                    "train_indices": [
                        original_index[i] for i in train_idx
                    ],
                    "test_indices": [
                        original_index[i] for i in test_idx
                    ],
                    "metrics": metrics,
                },
                model_path,
            )

        # ----------------------------------------------------
        # Fold-level results
        # ----------------------------------------------------

        row = {
            "patient": patient,
            "fold": int(fold_idx),
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "inner_best_score": float(inner_best_score),
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "f1": metrics["f1"],
            "roc_auc": metrics["roc_auc"],
            "model_path": (
                str(model_path)
                if model_path is not None
                else None
            ),
            "best_params": best_params,
        }

        patient_fold_rows.append(row)

        all_scores.append({
            k: v
            for k, v in row.items()
            if k != "best_params"
        })

        all_params.append({
            "patient": patient,
            "fold": int(fold_idx),
            "inner_best_score": float(inner_best_score),
            **best_params,
        })

        # ----------------------------------------------------
        # OOF predictions
        # ----------------------------------------------------

        all_preds.append(
            pd.DataFrame({
                # origin is included to match the LOPO outputs
                "origin": patient,
                "patient": patient,
                "fold": int(fold_idx),
                "position_index_within_patient": test_idx,
                "original_index": [
                    original_index[i]
                    for i in test_idx
                ],
                "y_true": y_test,
                "y_pred": y_pred,
                "y_score": y_score,
            })
        )

        print("Best params:", best_params)
        print(f"Inner best {SCORING}: {inner_best_score:.4f}")
        print(f"Outer accuracy: {metrics['accuracy']:.4f}")
        print(
            f"Outer balanced accuracy: "
            f"{metrics['balanced_accuracy']:.4f}"
        )
        print(f"Outer F1: {metrics['f1']:.4f}")

        if np.isfinite(metrics["roc_auc"]):
            print(f"Outer ROC-AUC: {metrics['roc_auc']:.4f}")
        else:
            print("Outer ROC-AUC: NaN")


    # ========================================================
    # FINAL MODEL FOR THIS PATIENT
    # ========================================================
    #
    # Trained on all cells from this patient.
    # NOT used for validation/performance reporting.
    # ========================================================

    if SAVE_FINAL_MODELS and patient_fold_rows:

        final_params, final_meta = choose_final_params(
            patient=patient,
            patient_fold_rows=patient_fold_rows,
        )

        final_pipe = make_pipe(
            MODEL_TYPE,
            random_state=RANDOM_STATE + 1000 * p_idx,
        )

        final_model = clone(final_pipe).set_params(**final_params)
        final_model.fit(X, y)

        final_model_path = (
            FINAL_MODEL_DIR
            / f"{safe_name(patient)}__FINAL_MODEL.joblib"
        )

        joblib.dump(
            {
                "model": final_model,
                "patient": patient,
                "model_type": MODEL_TYPE,
                "selected_features": selected_features,
                "target_map": TARGET_MAP,
                "final_params": final_params,
                "final_param_selection": final_meta,
                "training_indices": original_index,
                "note": (
                    "Final model trained on all cells from this patient. "
                    "Use outer OOF predictions for performance reporting."
                ),
            },
            final_model_path,
        )

        saved_final_params[str(patient)] = {
            "final_params": final_params,
            "final_param_selection": final_meta,
            "final_model_path": str(final_model_path),
            "model_type": MODEL_TYPE,
            "selected_features": selected_features,
            "target_map": TARGET_MAP,
            "scoring": SCORING,
            "top_k_features": TOP_K_FEATURES,
            "random_state": RANDOM_STATE,
        }

        save_json(
            saved_final_params,
            FINAL_PARAMS_PATH
        )

        print(f"Saved final model: {final_model_path}")


# ============================================================
# COLLECT FOLD-LEVEL RESULTS
# ============================================================

scores_df = pd.DataFrame(all_scores)
best_params_df = pd.DataFrame(all_params)

if not all_preds:
    raise RuntimeError("No valid OOF predictions were generated.")

predictions_df = pd.concat(
    all_preds,
    ignore_index=True
)

scores_df.to_csv(
    SCORES_PATH,
    index=False
)

best_params_df.to_csv(
    BEST_PARAMS_TABLE_PATH,
    index=False
)

predictions_df.to_csv(
    PREDICTIONS_PATH,
    index=False
)


# ============================================================
# PATIENT-LEVEL OOF PERFORMANCE
# ============================================================
#
# For each patient:
# concatenate test predictions from all outer folds and compute
# ONE cross-validated performance value for the whole patient.
#
# These are the values intended for Figure 3 and Table 2.
# ============================================================

patient_rows = []

for patient, g in predictions_df.groupby(
    "patient",
    sort=False
):
    metrics = calculate_complete_metrics(
        y_true=g["y_true"],
        y_pred=g["y_pred"],
        y_score=g["y_score"],
    )

    patient_rows.append({
        "patient": patient,
        "origin": patient,
        "n_cells": len(g),
        "n_retained": int((g["y_true"] == 0).sum()),
        "n_loss": int((g["y_true"] == 1).sum()),
        **metrics,
    })

patient_summary_df = pd.DataFrame(patient_rows)

patient_summary_df.to_csv(
    PATIENT_SUMMARY_PATH,
    index=False
)


# ============================================================
# POOLED OOF PERFORMANCE
# ============================================================

pooled_metrics = calculate_complete_metrics(
    y_true=predictions_df["y_true"],
    y_pred=predictions_df["y_pred"],
    y_score=predictions_df["y_score"],
)


# ============================================================
# SUMMARY ACROSS PATIENTS
# ============================================================
#
# Patient-level mean/SD and median/IQR give each patient equal
# statistical weight.
# ============================================================

metric_names = [
    "accuracy",
    "balanced_accuracy",
    "roc_auc",
    "sensitivity_loss",
    "specificity_retained",
    "precision_loss",
    "recall_loss",
    "f1_loss",
]

summary_rows = []

for metric in metric_names:
    values = patient_summary_df[metric].dropna()

    summary_rows.append({
        "metric": metric,
        "pooled_oof": pooled_metrics[metric],
        "patient_mean": values.mean(),
        "patient_sd": values.std(),
        "patient_median": values.median(),
        "patient_q1": values.quantile(0.25),
        "patient_q3": values.quantile(0.75),
    })

overall_summary_df = pd.DataFrame(summary_rows)

overall_summary_df.to_csv(
    OVERALL_SUMMARY_PATH,
    index=False
)


# ============================================================
# CONSOLE RESULTS
# ============================================================

print("\n\n==============================")
print("Scores by patient and fold")
print("==============================")
print(scores_df)


print("\n\n==============================")
print("Patient-level OOF performance")
print("==============================")

print(
    patient_summary_df[
        [
            "patient",
            "n_cells",
            "balanced_accuracy",
            "roc_auc",
            "sensitivity_loss",
            "specificity_retained",
            "f1_loss",
        ]
    ].to_string(index=False)
)


print("\n\n==============================")
print("Summary across patients")
print("==============================")

print(
    overall_summary_df.to_string(index=False)
)


print("\n\n==============================")
print("Global pooled intra-patient OOF performance")
print("==============================")

for metric, value in pooled_metrics.items():
    print(f"{metric:24s}: {value:.4f}")


print("\nConfusion matrix:")
print(
    confusion_matrix(
        predictions_df["y_true"],
        predictions_df["y_pred"]
    )
)


print("\nClassification report:")
print(
    classification_report(
        predictions_df["y_true"],
        predictions_df["y_pred"],
        digits=4,
    )
)


# ============================================================
# SAVED OUTPUTS
# ============================================================

print("\n\nSaved outputs:")
print(f"OOF predictions:       {PREDICTIONS_PATH}")
print(f"Fold scores:           {SCORES_PATH}")
print(f"Patient summary:       {PATIENT_SUMMARY_PATH}")
print(f"Overall summary:       {OVERALL_SUMMARY_PATH}")
print(f"Best params table:     {BEST_PARAMS_TABLE_PATH}")
print(f"Selected features:     {SELECTED_FEATURES_PATH}")
print(f"Patient class counts:  {PATIENT_CLASS_COUNTS_PATH}")
print(f"Fold params JSON:      {FOLD_PARAMS_PATH}")
print(f"Final params JSON:     {FINAL_PARAMS_PATH}")
print(f"Fold splits JSON:      {FOLD_SPLITS_PATH}")
print(f"Optuna database:       {OPTUNA_DB_PATH}")
print(f"Fold models folder:    {FOLD_MODEL_DIR}")
print(f"Final models folder:   {FINAL_MODEL_DIR}")
