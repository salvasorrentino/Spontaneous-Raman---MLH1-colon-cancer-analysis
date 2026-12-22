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
import shap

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

RUN_OPTUNA = True
N_TRIALS = 50
RANDOM_STATE = 42
SCORING = "balanced_accuracy"

INNER_K = 4
FINAL_INNER_K = 5

N_OPTUNA_JOBS = 4
XGB_N_JOBS = 2

SAVE_FOLD_MODELS = True
SAVE_FINAL_MODEL = True

TARGET_MAP = {
    "positive": 0,   # MLH1-retained
    "negative": 1,   # MLH1-loss
}

PATIENT_COL = "origin"
TARGET_COL = "target"
TOP_K_FEATURES = 300


# SHAP
RUN_SHAP = True
SHAP_MAX_CELLS_PER_PATIENT = 2000
SHAP_TOP_N_DEPENDENCE = 6
SHAP_TOP_N_LOCAL = 12
SHAP_RANDOM_STATE = 123


# ============================================================
# OUTPUT PATHS
# ============================================================

ARTIFACT_DIR = Path("saved_models/lopo_patient_out_N15")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

FOLD_MODEL_DIR = ARTIFACT_DIR / "fold_models"
FOLD_MODEL_DIR.mkdir(parents=True, exist_ok=True)

FINAL_MODEL_DIR = ARTIFACT_DIR / "final_model"
FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)

SHAP_DIR = ARTIFACT_DIR / "shap"
SHAP_DIR.mkdir(parents=True, exist_ok=True)

OUTER_PARAMS_PATH = ARTIFACT_DIR / "selected_params_by_lopo_fold.json"
FINAL_PARAMS_PATH = ARTIFACT_DIR / "selected_final_params.json"

OPTUNA_DB_PATH = ARTIFACT_DIR / "optuna_lopo_studies.db"
OPTUNA_STORAGE = f"sqlite:///{OPTUNA_DB_PATH.resolve().as_posix()}"

SCORES_PATH = ARTIFACT_DIR / "scores_lopo.csv"
PARAMS_TABLE_PATH = ARTIFACT_DIR / "best_params_lopo.csv"
PREDICTIONS_PATH = ARTIFACT_DIR / "predictions_lopo.csv"
PLOT_PATH = ARTIFACT_DIR / "lopo_performance.png"

SHAP_RAW_PATH = SHAP_DIR / "shap_oof_raw.joblib"
SHAP_GLOBAL_PATH = SHAP_DIR / "shap_global_importance.csv"
SHAP_PATIENT_ABS_PATH = SHAP_DIR / "shap_patient_mean_abs.csv"
SHAP_PATIENT_CLASS_PATH = SHAP_DIR / "shap_patient_class_mean_signed.csv"
SHAP_PATIENT_DELTA_PATH = SHAP_DIR / "shap_patient_delta_signed.csv"
SHAP_SPECTRAL_PATH = SHAP_DIR / "shap_spectral_importance.csv"
SHAP_DEPENDENCE_PATH = SHAP_DIR / "shap_top_feature_dependence.csv"
SHAP_LOCAL_PATH = SHAP_DIR / "shap_representative_local.csv"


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

def get_scale_pos_weight(y):
    n_neg = np.sum(np.asarray(y) == 0)   # MLH1-retained
    n_pos = np.sum(np.asarray(y) == 1)   # MLH1-loss

    if n_pos == 0:
        return 1.0

    return float(n_neg / n_pos)

def make_pipeline_model(model_type="svm", random_state=42):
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

    if model_type == "xgb":
        return Pipeline([
            # ("scaler1", StandardScaler()),
            ("clf", XGBClassifier(
                random_state=random_state,
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=XGB_N_JOBS,
                verbosity=0,
            )),
        ])

    raise ValueError("model_type must be 'svm' or 'xgb'.")


def suggest_params(trial, model_type, n_features):
    max_pca = min(n_features - 1, 80)
    min_pca = min(10, max_pca)

    if model_type == "svm":
        if max_pca < 2:
            raise ValueError("Too few features for PCA.")

        return {
            "pca__n_components": trial.suggest_int(
                "pca__n_components",
                low=max(2, min_pca),
                high=max_pca,
                step=5,
            ),
            "clf__C": trial.suggest_float(
                "clf__C", 1e-2, 1e2, log=True
            ),
            "clf__gamma": trial.suggest_float(
                "clf__gamma", 1e-4, 1e-1, log=True
            ),
        }

    if model_type == "xgb":
        return {
            "clf__n_estimators": trial.suggest_int(
                "clf__n_estimators",
                80,
                220,
                step=20,
            ),

            "clf__max_depth": trial.suggest_int(
                "clf__max_depth",
                2,
                4,
            ),

            "clf__learning_rate": trial.suggest_float(
                "clf__learning_rate",
                0.025,
                0.12,
                log=True,
            ),

            "clf__subsample": trial.suggest_float(
                "clf__subsample",
                0.75,
                1.0,
            ),

            "clf__colsample_bytree": trial.suggest_float(
                "clf__colsample_bytree",
                0.70,
                1.0,
            ),

            "clf__min_child_weight": trial.suggest_float(
                "clf__min_child_weight",
                1.0,
                6.0,
            ),

            "clf__gamma": trial.suggest_float(
                "clf__gamma",
                0.0,
                1.0,
            ),

            "clf__reg_lambda": trial.suggest_float(
                "clf__reg_lambda",
                0.2,
                3.0,
                log=True,
            ),

            "clf__reg_alpha": trial.suggest_float(
                "clf__reg_alpha",
                1e-4,
                0.5,
                log=True,
            ),
        }

    raise ValueError("model_type must be 'svm' or 'xgb'.")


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
        raise ValueError(
            "Too few patients in the training fold for inner tuning."
        )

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

            if model_type == "xgb":
                spw = get_scale_pos_weight(y[tr_idx])
                model.set_params(clf__scale_pos_weight=spw)

            model.fit(X[tr_idx], y[tr_idx])

            score = scorer(model, X[val_idx], y[val_idx])
            fold_scores.append(score)

            trial.report(
                float(np.mean(fold_scores)),
                step=step
            )

            # if trial.should_prune():
            #     raise optuna.TrialPruned()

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
        # pruner=optuna.pruners.MedianPruner(
        #     n_startup_trials=8,
        #     n_warmup_steps=1,
        # ),
    )

    finished_trials = [
        t for t in study.trials
        if t.state in [TrialState.COMPLETE, TrialState.PRUNED]
    ]

    remaining_trials = max(
        0,
        N_TRIALS - len(finished_trials)
    )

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

    if not completed_trials:
        raise RuntimeError(
            f"No completed Optuna trials for {study_key}."
        )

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
        "balanced_accuracy": balanced_accuracy_score(
            y_test, y_pred
        ),
        "f1": f1_score(
            y_test, y_pred, zero_division=0
        ),
        "roc_auc": auc,
    }

    return y_pred, y_score, metrics


# ============================================================
# SHAP UTILS
# ============================================================

def sample_for_shap(y, max_n, seed):
    """
    Balanced retained/loss sampling inside each held-out patient.
    """
    y = np.asarray(y)

    if len(y) <= max_n:
        return np.arange(len(y))

    rng = np.random.default_rng(seed)
    classes = np.unique(y)

    if len(classes) != 2:
        return np.sort(
            rng.choice(len(y), size=max_n, replace=False)
        )

    selected = []
    n_each = max_n // 2

    for cls in classes:
        idx = np.where(y == cls)[0]
        n = min(len(idx), n_each)

        selected.extend(
            rng.choice(idx, size=n, replace=False)
        )

    selected = np.array(selected, dtype=int)

    if len(selected) < max_n:
        remaining = np.setdiff1d(
            np.arange(len(y)),
            selected
        )

        n_extra = min(
            max_n - len(selected),
            len(remaining)
        )

        selected = np.concatenate([
            selected,
            rng.choice(
                remaining,
                size=n_extra,
                replace=False
            )
        ])

    return np.sort(selected)


def compute_xgb_shap(model, X_raw):
    """
    SHAP values for class 1 = MLH1-loss.

    SHAP is calculated on the transformed data actually seen
    by XGBoost, while raw feature values are stored separately
    for plotting and interpretation.
    """
    X_model = X_raw

    for _, step in model.steps[:-1]:
        X_model = step.transform(X_model)

    clf = model.named_steps["clf"]

    explainer = shap.TreeExplainer(clf)

    explanation = explainer(
        X_model,
        check_additivity=False
    )

    values = np.asarray(explanation.values)
    base_values = np.asarray(explanation.base_values)

    # Some SHAP versions return one output dimension per class
    if values.ndim == 3:
        if values.shape[-1] == 2:
            values = values[:, :, 1]
        else:
            raise ValueError(
                f"Unexpected SHAP shape: {values.shape}"
            )

    if base_values.ndim == 2:
        if base_values.shape[-1] == 2:
            base_values = base_values[:, 1]

    if base_values.ndim == 0:
        base_values = np.repeat(
            float(base_values),
            len(X_raw)
        )

    if len(base_values) == 1 and len(X_raw) > 1:
        base_values = np.repeat(
            base_values[0],
            len(X_raw)
        )

    return (
        values.astype(np.float32),
        np.asarray(base_values).reshape(-1).astype(np.float32),
    )


def feature_to_raman_shifts(feature):
    """
    Maps common spectral feature names back to Raman shifts.

    Examples:
        "1003.2" -> [1003.2]
        "B3_1003" -> [1003]
        "B3_1003_over_B10_1450" -> [1003, 1450]
    """
    s = str(feature)

    try:
        return [float(s)]
    except ValueError:
        pass

    shifts = re.findall(
        r"B\d+_(\d+(?:\.\d+)?)",
        s
    )

    return [float(x) for x in shifts]


def save_shap_summaries(
    shap_values,
    feature_values,
    base_values,
    meta,
    feature_names,
):
    meta = meta.reset_index(drop=True)

    shap_df = pd.DataFrame(
        shap_values,
        columns=feature_names
    )

    abs_shap_df = shap_df.abs()

    # --------------------------------------------------------
    # Patient-level mean absolute SHAP
    # --------------------------------------------------------

    patient_abs = abs_shap_df.copy()
    patient_abs.insert(
        0,
        "origin",
        meta["origin"].values
    )

    patient_abs = (
        patient_abs
        .groupby("origin")[feature_names]
        .mean()
        .reset_index()
    )

    patient_abs.to_csv(
        SHAP_PATIENT_ABS_PATH,
        index=False
    )

    # --------------------------------------------------------
    # Mean signed SHAP by patient and true class
    # --------------------------------------------------------

    patient_class = shap_df.copy()
    patient_class.insert(
        0,
        "y_true",
        meta["y_true"].values
    )
    patient_class.insert(
        0,
        "origin",
        meta["origin"].values
    )

    patient_class = (
        patient_class
        .groupby(["origin", "y_true"])[feature_names]
        .mean()
        .reset_index()
    )

    patient_class.to_csv(
        SHAP_PATIENT_CLASS_PATH,
        index=False
    )

    # --------------------------------------------------------
    # Loss - retained signed SHAP difference per patient
    # --------------------------------------------------------

    retained = (
        patient_class[
            patient_class["y_true"] == 0
        ]
        .set_index("origin")[feature_names]
    )

    loss = (
        patient_class[
            patient_class["y_true"] == 1
        ]
        .set_index("origin")[feature_names]
    )

    common = retained.index.intersection(
        loss.index
    )

    delta = (
        loss.loc[common]
        - retained.loc[common]
    )

    delta.index.name = "origin"

    delta.reset_index().to_csv(
        SHAP_PATIENT_DELTA_PATH,
        index=False
    )

    # --------------------------------------------------------
    # Global importance
    # --------------------------------------------------------

    macro_abs = (
        patient_abs
        .set_index("origin")[feature_names]
        .mean()
    )

    pooled_abs = abs_shap_df.mean()

    median_delta = delta.median()

    direction_consistency = {}

    for feature in feature_names:
        reference_sign = np.sign(
            median_delta[feature]
        )

        if reference_sign == 0:
            direction_consistency[feature] = np.nan
        else:
            direction_consistency[feature] = np.mean(
                np.sign(delta[feature])
                == reference_sign
            )

    global_importance = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap_macro_patient": [
            macro_abs[f]
            for f in feature_names
        ],
        "mean_abs_shap_pooled": [
            pooled_abs[f]
            for f in feature_names
        ],
        "median_delta_signed_shap_loss_minus_retained": [
            median_delta[f]
            for f in feature_names
        ],
        "direction_consistency": [
            direction_consistency[f]
            for f in feature_names
        ],
    })

    global_importance = (
        global_importance
        .sort_values(
            "mean_abs_shap_macro_patient",
            ascending=False
        )
        .reset_index(drop=True)
    )

    global_importance.insert(
        0,
        "rank",
        np.arange(1, len(global_importance) + 1)
    )

    global_importance.to_csv(
        SHAP_GLOBAL_PATH,
        index=False
    )

    # --------------------------------------------------------
    # Raman spectral importance map
    # --------------------------------------------------------

    spectral_rows = []

    for _, row in global_importance.iterrows():
        shifts = feature_to_raman_shifts(
            row["feature"]
        )

        if not shifts:
            continue

        # Split feature importance equally across involved bands
        weight = (
            row["mean_abs_shap_macro_patient"]
            / len(shifts)
        )

        signed_weight = (
            row[
                "median_delta_signed_shap_loss_minus_retained"
            ]
            / len(shifts)
        )

        for shift in shifts:
            spectral_rows.append({
                "raman_shift": shift,
                "feature": row["feature"],
                "importance_contribution": weight,
                "signed_contribution": signed_weight,
            })

    if spectral_rows:
        spectral_long = pd.DataFrame(
            spectral_rows
        )

        spectral_summary = (
            spectral_long
            .groupby("raman_shift")
            .agg(
                mean_abs_shap=(
                    "importance_contribution",
                    "sum"
                ),
                signed_shap=(
                    "signed_contribution",
                    "sum"
                ),
                n_contributing_features=(
                    "feature",
                    "nunique"
                ),
            )
            .reset_index()
            .sort_values("raman_shift")
        )

        spectral_summary.to_csv(
            SHAP_SPECTRAL_PATH,
            index=False
        )

    else:
        print(
            "\nWarning: no SHAP features could be mapped "
            "to Raman shifts."
        )

    # --------------------------------------------------------
    # Dependence data for top features
    # --------------------------------------------------------

    top_dependence = (
        global_importance
        .head(SHAP_TOP_N_DEPENDENCE)["feature"]
        .tolist()
    )

    dependence_rows = []

    for feature in top_dependence:
        j = feature_names.index(feature)

        tmp = meta[
            [
                "origin",
                "original_index",
                "y_true",
                "y_pred",
                "y_score",
            ]
        ].copy()

        tmp["feature"] = feature
        tmp["feature_value"] = feature_values[:, j]
        tmp["shap_value"] = shap_values[:, j]

        dependence_rows.append(tmp)

    pd.concat(
        dependence_rows,
        ignore_index=True
    ).to_csv(
        SHAP_DEPENDENCE_PATH,
        index=False
    )

    # --------------------------------------------------------
    # Representative local explanations
    # --------------------------------------------------------

    local_rows = []

    for cls, cls_name in [
        (0, "MLH1-retained"),
        (1, "MLH1-loss"),
    ]:
        candidates = np.where(
            (meta["y_true"].values == cls)
            & (meta["y_pred"].values == cls)
        )[0]

        if len(candidates) == 0:
            candidates = np.where(
                meta["y_true"].values == cls
            )[0]

        if len(candidates) == 0:
            continue

        # Representative rather than most-confident:
        # choose score closest to the class median
        median_score = np.median(
            meta.loc[
                candidates,
                "y_score"
            ]
        )

        selected = candidates[
            np.argmin(
                np.abs(
                    meta.loc[
                        candidates,
                        "y_score"
                    ].to_numpy()
                    - median_score
                )
            )
        ]

        order = np.argsort(
            np.abs(shap_values[selected])
        )[::-1][:SHAP_TOP_N_LOCAL]

        for rank, j in enumerate(order, start=1):
            local_rows.append({
                "example_class": cls_name,
                "rank": rank,
                "origin": meta.loc[selected, "origin"],
                "original_index": meta.loc[
                    selected,
                    "original_index"
                ],
                "y_true": meta.loc[selected, "y_true"],
                "y_pred": meta.loc[selected, "y_pred"],
                "y_score": meta.loc[selected, "y_score"],
                "base_value": base_values[selected],
                "feature": feature_names[j],
                "feature_value": feature_values[selected, j],
                "shap_value": shap_values[selected, j],
                "abs_shap": abs(
                    shap_values[selected, j]
                ),
            })

    pd.DataFrame(
        local_rows
    ).to_csv(
        SHAP_LOCAL_PATH,
        index=False
    )

    return global_importance


# ============================================================
# LOAD DATA
# ============================================================

feature_rank_table = pd.read_pickle(
    "data/feature_rank_table.pickle"
)

df_model = pd.read_pickle(
    "data/dtf_all_classifier.pickle"
)

df_model.columns = df_model.columns.astype(str)

df_model = df_model.loc[
    :,
    ~df_model.columns.duplicated()
]


selected_features = (
    feature_rank_table["feature"]
    .head(TOP_K_FEATURES)
    .astype(str)
    .tolist()
)

missing_features = [
    f for f in selected_features
    if f not in df_model.columns
]

if missing_features:
    raise ValueError(
        f"Feature mancanti in df_model: "
        f"{missing_features[:10]}"
    )

df_xgb = df_model.copy()

X_all = df_xgb[
    selected_features
].to_numpy(
    dtype=np.float32
)

y_all = make_binary_target(
    df_xgb[TARGET_COL],
    TARGET_MAP
).to_numpy()

groups_all = (
    df_xgb[PATIENT_COL]
    .astype(str)
    .to_numpy()
)


print("Shape X:", X_all.shape)

print("\nClass counts:")
print(
    pd.Series(y_all).value_counts()
)

print("\nPatients:")
print(
    pd.Series(groups_all).value_counts()
)

if RUN_SHAP and MODEL_TYPE != "xgb":
    raise ValueError(
        "The current SHAP block uses TreeExplainer "
        "and is configured for MODEL_TYPE='xgb'."
    )


# ============================================================
# LOAD SAVED PARAMS
# ============================================================

saved_outer_params = load_json(
    OUTER_PARAMS_PATH
)

saved_final_params = load_json(
    FINAL_PARAMS_PATH
)


# ============================================================
# OUTER LEAVE-ONE-PATIENT-OUT
# ============================================================

logo = LeaveOneGroupOut()

outer_scores = []
outer_best_params = []
outer_predictions = []

# SHAP data collected from held-out patients only
shap_values_all = []
shap_feature_values_all = []
shap_base_values_all = []
shap_metadata_all = []

n_outer_folds = pd.Series(
    groups_all
).nunique()


for fold_idx, (train_idx, test_idx) in enumerate(
    logo.split(
        X_all,
        y_all,
        groups=groups_all
    ),
    start=1,
):

    test_patient = str(
        groups_all[test_idx][0]
    )

    print("=" * 70)
    print(
        f"Outer fold "
        f"{fold_idx}/{n_outer_folds} | "
        f"Test patient: {test_patient}"
    )

    X_train = X_all[train_idx]
    X_test = X_all[test_idx]

    y_train = y_all[train_idx]
    y_test = y_all[test_idx]

    groups_train = groups_all[train_idx]

    fold_key = (
        f"fold_{fold_idx:03d}"
        f"__test_{safe_name(test_patient)}"
    )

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

    best_model = clone(
        base_pipe
    ).set_params(
        **best_params
    )

    if MODEL_TYPE == "xgb":
        scale_pos_weight = get_scale_pos_weight(y_train)

        best_model.set_params(
            clf__scale_pos_weight=scale_pos_weight
        )

        print(
            f"scale_pos_weight: "
            f"{scale_pos_weight:.3f}"
        )

    best_model.fit(
        X_train,
        y_train
    )

    y_pred, y_score, metrics = predict_and_score(
        best_model,
        X_test,
        y_test,
    )

    # --------------------------------------------------------
    # SHAP on the held-out patient
    # --------------------------------------------------------

    if RUN_SHAP:
        shap_pos = sample_for_shap(
            y_test,
            max_n=SHAP_MAX_CELLS_PER_PATIENT,
            seed=SHAP_RANDOM_STATE + fold_idx,
        )

        shap_values, shap_base = compute_xgb_shap(
            best_model,
            X_test[shap_pos],
        )

        shap_values_all.append(
            shap_values
        )

        # Raw/unscaled feature values for plots
        shap_feature_values_all.append(
            X_test[shap_pos].copy()
        )

        shap_base_values_all.append(
            shap_base
        )

        shap_metadata_all.append(
            pd.DataFrame({
                "fold": fold_idx,
                "origin": groups_all[
                    test_idx[shap_pos]
                ],
                "position_index": test_idx[
                    shap_pos
                ],
                "original_index": df_xgb.index[
                    test_idx[shap_pos]
                ],
                "y_true": y_test[
                    shap_pos
                ],
                "y_pred": y_pred[
                    shap_pos
                ],
                "y_score": y_score[
                    shap_pos
                ],
            })
        )

    # --------------------------------------------------------
    # Save fold model
    # --------------------------------------------------------

    model_path = None

    if SAVE_FOLD_MODELS:
        model_path = (
            FOLD_MODEL_DIR
            / f"{fold_key}.joblib"
        )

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
                "train_position_indices":
                    train_idx.tolist(),
                "test_position_indices":
                    test_idx.tolist(),
                "scale_pos_weight": scale_pos_weight,
                "train_original_indices":
                    df_xgb.index[
                        train_idx
                    ].tolist(),
                "test_original_indices":
                    df_xgb.index[
                        test_idx
                    ].tolist(),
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
        "balanced_accuracy":
            metrics["balanced_accuracy"],
        "f1": metrics["f1"],
        "roc_auc": metrics["roc_auc"],
        "scale_pos_weight": scale_pos_weight,
        "model_path":
            str(model_path)
            if model_path is not None
            else None,
    })

    outer_best_params.append({
        "fold": fold_idx,
        "test_patient": test_patient,
        "inner_best_score": best_score_inner,
        **best_params,
    })

    fold_pred_df = pd.DataFrame({
        "position_index": test_idx,
        "original_index":
            df_xgb.index[test_idx],
        "origin":
            groups_all[test_idx],
        "y_true": y_test,
        "y_pred": y_pred,
        "y_score": y_score,
    })

    outer_predictions.append(
        fold_pred_df
    )

    print("Best params:", best_params)
    print(
        f"Inner best {SCORING}: "
        f"{best_score_inner:.4f}"
    )
    print(
        f"Outer accuracy: "
        f"{metrics['accuracy']:.4f}"
    )
    print(
        f"Outer balanced accuracy: "
        f"{metrics['balanced_accuracy']:.4f}"
    )
    print(
        f"Outer f1: "
        f"{metrics['f1']:.4f}"
    )

    if np.isfinite(metrics["roc_auc"]):
        print(
            f"Outer roc_auc: "
            f"{metrics['roc_auc']:.4f}"
        )
    else:
        print("Outer roc_auc: NaN")


# ============================================================
# COLLECT OUTER RESULTS
# ============================================================

scores_df = pd.DataFrame(
    outer_scores
)

best_params_df = pd.DataFrame(
    outer_best_params
)

if not outer_predictions:
    raise RuntimeError(
        "No outer predictions were generated."
    )

predictions_df = pd.concat(
    outer_predictions,
    axis=0,
    ignore_index=True
)

scores_df.to_csv(
    SCORES_PATH,
    index=False
)

best_params_df.to_csv(
    PARAMS_TABLE_PATH,
    index=False
)

predictions_df.to_csv(
    PREDICTIONS_PATH,
    index=False
)

scores_df.to_pickle(
    ARTIFACT_DIR / "scores_lopo.pickle"
)

best_params_df.to_pickle(
    ARTIFACT_DIR / "best_params_lopo.pickle"
)

predictions_df.to_pickle(
    ARTIFACT_DIR / "predictions_lopo.pickle"
)


print("\nScores by outer fold:")
print(scores_df)

print("\nMean metrics across outer folds:")
print(
    scores_df[
        [
            "accuracy",
            "balanced_accuracy",
            "f1",
            "roc_auc",
        ]
    ].mean()
)

print("\nStandard deviation across outer folds:")
print(
    scores_df[
        [
            "accuracy",
            "balanced_accuracy",
            "f1",
            "roc_auc",
        ]
    ].std()
)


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
print(
    f"Accuracy:           "
    f"{global_acc:.4f}"
)
print(
    f"Balanced accuracy:  "
    f"{global_bacc:.4f}"
)
print(
    f"F1 score:           "
    f"{global_f1:.4f}"
)

if np.isfinite(global_auc):
    print(
        f"ROC AUC:            "
        f"{global_auc:.4f}"
    )
else:
    print("ROC AUC:            NaN")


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
# SHAP SUMMARY
# ============================================================

if RUN_SHAP:
    if not shap_values_all:
        raise RuntimeError(
            "No SHAP values were generated."
        )

    shap_values_oof = np.vstack(
        shap_values_all
    )

    shap_feature_values_oof = np.vstack(
        shap_feature_values_all
    )

    shap_base_values_oof = np.concatenate(
        shap_base_values_all
    )

    shap_meta = pd.concat(
        shap_metadata_all,
        ignore_index=True
    )

    joblib.dump(
        {
            "shap_values":
                shap_values_oof,
            "feature_values":
                shap_feature_values_oof,
            "base_values":
                shap_base_values_oof,
            "metadata":
                shap_meta,
            "feature_names":
                selected_features,
            "target_map":
                TARGET_MAP,
            "note": (
                "SHAP values calculated only on held-out "
                "LOPO patients. Positive SHAP values push "
                "the model toward class 1 = MLH1-loss."
            ),
        },
        SHAP_RAW_PATH,
    )

    global_shap = save_shap_summaries(
        shap_values=
            shap_values_oof,
        feature_values=
            shap_feature_values_oof,
        base_values=
            shap_base_values_oof,
        meta=
            shap_meta,
        feature_names=
            selected_features,
    )

    print("\nTop SHAP features:")
    print(
        global_shap.head(15)
    )


# ============================================================
# PLOT OUTER FOLD PERFORMANCE
# ============================================================

fig, ax = plt.subplots(
    1,
    1,
    figsize=(10, 4)
)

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

ax.set_title(
    f"Leave-One-Patient-Out performance "
    f"({MODEL_TYPE.upper()})"
)

ax.set_xticks(
    scores_df["fold"]
)

ax.set_ylim(
    0,
    1
)

ax.grid(
    alpha=0.3
)

ax.legend()

plt.tight_layout()

plt.savefig(
    PLOT_PATH,
    dpi=300
)

plt.show()


# ============================================================
# FINAL MODEL ON ALL DATA
# ============================================================

if SAVE_FINAL_MODEL:
    print("\n" + "=" * 70)
    print(
        "Training final model on all data"
    )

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
        inner_k=min(
            FINAL_INNER_K,
            pd.Series(
                groups_all
            ).nunique()
        ),
    )

    final_model = clone(
        final_base_pipe
    ).set_params(
        **final_params
    )

    if MODEL_TYPE == "xgb":
        final_scale_pos_weight = get_scale_pos_weight(y_all)

        final_model.set_params(
            clf__scale_pos_weight=final_scale_pos_weight
        )

        print(
            f"Final scale_pos_weight: "
            f"{final_scale_pos_weight:.3f}"
        )

    final_model.fit(
        X_all,
        y_all
    )

    final_model_path = (
        FINAL_MODEL_DIR
        / "final_model_all_data.joblib"
    )

    joblib.dump(
        {
            "model":
                final_model,
            "model_type":
                MODEL_TYPE,
            "selected_features":
                selected_features,
            "target_map":
                TARGET_MAP,
            "final_params":
                final_params,
            "final_inner_cv_score":
                final_best_score,
            "scoring":
                SCORING,
            "training_position_indices":
                np.arange(
                    len(y_all)
                ).tolist(),
            "training_original_indices":
                df_xgb.index.tolist(),
            "note": (
                "Final model trained on all available data. "
                "Use leave-one-patient-out results "
                "for performance reporting."
            ),
        },
        final_model_path,
    )

    saved_final_params[
        final_key
    ][
        "final_model_path"
    ] = str(
        final_model_path
    )

    save_json(
        saved_final_params,
        FINAL_PARAMS_PATH
    )

    print("\nFinal best params:")
    print(
        final_params
    )

    print(
        f"\nFinal best inner-CV "
        f"{SCORING}:"
    )
    print(
        final_best_score
    )

    print(
        "\nSaved final model to:"
    )
    print(
        final_model_path
    )


# ============================================================
# SAVED OUTPUTS
# ============================================================

print("\nSaved outputs:")
print(
    f"Outer scores:       "
    f"{SCORES_PATH}"
)
print(
    f"Outer predictions:  "
    f"{PREDICTIONS_PATH}"
)
print(
    f"Outer params table: "
    f"{PARAMS_TABLE_PATH}"
)
print(
    f"Outer params JSON:  "
    f"{OUTER_PARAMS_PATH}"
)
print(
    f"Final params JSON:  "
    f"{FINAL_PARAMS_PATH}"
)
print(
    f"Optuna database:    "
    f"{OPTUNA_DB_PATH}"
)
print(
    f"Fold models:        "
    f"{FOLD_MODEL_DIR}"
)
print(
    f"Final model:        "
    f"{FINAL_MODEL_DIR}"
)
print(
    f"Plot:               "
    f"{PLOT_PATH}"
)

if RUN_SHAP:
    print("\nSHAP outputs:")
    print(
        f"Raw OOF SHAP:       "
        f"{SHAP_RAW_PATH}"
    )
    print(
        f"Global importance:  "
        f"{SHAP_GLOBAL_PATH}"
    )
    print(
        f"Patient mean |SHAP|:"
        f" {SHAP_PATIENT_ABS_PATH}"
    )
    print(
        f"Patient/class SHAP: "
        f"{SHAP_PATIENT_CLASS_PATH}"
    )
    print(
        f"Patient delta SHAP: "
        f"{SHAP_PATIENT_DELTA_PATH}"
    )
    print(
        f"Spectral SHAP map:  "
        f"{SHAP_SPECTRAL_PATH}"
    )
    print(
        f"Dependence data:    "
        f"{SHAP_DEPENDENCE_PATH}"
    )
    print(
        f"Local examples:     "
        f"{SHAP_LOCAL_PATH}"
    )