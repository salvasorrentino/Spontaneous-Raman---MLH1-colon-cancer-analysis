# main.py

import os
import copy
import random
import numpy as np
import pandas as pd
import torch
from pathlib import Path

from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
    f1_score,
    accuracy_score,
    roc_auc_score,
)

from Scripts.utils_spectral_unet import SpectralUNet, RamanDataset, SpectralOnlyNet, SpectralSpatialNet
from Scripts.data_upload_unet import samples

import matplotlib.pyplot as plt


# ============================================================
# SETTINGS
# ============================================================

SEED = 42

MODEL_NAME = "unet"   # "unet", "spectral_spatial", "spectral_only"
SPATIAL_LAYERS = 3                # only SpectralSpatialNet
SPATIAL_WIDTH = 32

MAX_EPOCHS = 300
EARLY_PATIENCE = 20
MIN_EPOCH = 70
LR_PATIENCE = 10
LEARNING_RATE = 1e-3
MIN_LR = 1e-5
WEIGHT_DECAY = 1e-4
ALPHA = 0.6                       # loss parameter

BATCH_SIZE = 1
NUM_WORKERS = 0

USE_AMP = True
USE_FUSED_ADAMW = True

CACHE_DIR = "./raman_unet_cache"
RESULTS_DIR = "./results_virtual_staining"


# ============================================================
# UTILITIES
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(name, n_bands):
    if name == "unet":
        return SpectralUNet(n_bands, n_classes=3)

    if name == "spectral_spatial":
        return SpectralSpatialNet(
            n_bands,
            n_classes=3,
            spatial_layers=SPATIAL_LAYERS,
            width=SPATIAL_WIDTH
        )

    if name == "spectral_only":
        return SpectralOnlyNet(n_bands, n_classes=3)

    raise ValueError(f"Unknown model: {name}")

def make_loader(sample_list, shuffle, device, batch_size=1):
    dataset = RamanDataset(sample_list)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    return dataset, loader

# def make_loader(sample_list, shuffle, device, batch_size=1):
#     dataset = RamanDataset(sample_list, cache_dir=CACHE_DIR)
#
#     loader = DataLoader(
#         dataset,
#         batch_size=batch_size,
#         shuffle=shuffle,
#         num_workers=NUM_WORKERS,
#         pin_memory=(device.type == "cuda"),
#         persistent_workers=(NUM_WORKERS > 0)
#     )
#
#     return dataset, loader


def get_class_weights(train_samples):
    counts = torch.zeros(3, dtype=torch.float64)

    for sample in train_samples:
        labels = np.asarray(pd.read_pickle(sample["labels"]), dtype=np.int64)
        y = torch.from_numpy(labels)
        valid = y >= 0
        counts += torch.bincount(y[valid].flatten(), minlength=3)

    if torch.any(counts == 0):
        raise ValueError(f"Missing class in training fold: {counts}")

    weights = (counts.sum() / (3 * counts)) ** ALPHA
    weights /= weights.mean()

    return counts.float(), weights.float()


# ============================================================
# TRAIN
# ============================================================

def train_model(model, train_loader, val_loader, loss_fn, device):

    fused = USE_FUSED_ADAMW and device.type == "cuda"

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        fused=fused
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        mode="min",
        factor=0.8,
        patience=LR_PATIENCE,
        min_lr=MIN_LR
    )

    amp = USE_AMP and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best_val = np.inf
    best_epoch = -1
    best_state = None
    bad_epochs = 0
    history = []

    for epoch in range(MAX_EPOCHS):

        # ---------- TRAIN ----------
        model.train()
        train_loss = 0

        for X, y in train_loader:
            X = X.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(X)
                loss = loss_fn(logits, y)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # ---------- VALIDATION ----------
        model.eval()
        val_loss = 0

        with torch.no_grad():
            for X, y in val_loader:
                X = X.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)

                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    val_loss += loss_fn(model(X), y).item()

        val_loss /= len(val_loader)
        scheduler.step(val_loss)

        lr = opt.param_groups[0]["lr"]
        history.append([epoch, train_loss, val_loss, lr])

        # ---------- EARLY STOPPING ----------
        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

            if epoch >= MIN_EPOCH - 1:
                bad_epochs = 0

        elif epoch >= MIN_EPOCH - 1:
            bad_epochs += 1

        if epoch >= MIN_EPOCH - 1 and bad_epochs >= EARLY_PATIENCE:
            print(f"Early stopping at epoch {epoch} | best epoch={best_epoch}")
            break

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | train={train_loss:.4f} | val={val_loss:.4f} | lr={lr:.2e}")

    model.load_state_dict(best_state)

    history = pd.DataFrame(
        history,
        columns=["epoch", "train_loss", "val_loss", "lr"]
    )

    return model, history, best_epoch, best_val


# ============================================================
# TEST
# ============================================================

def test_model(model, test_samples, device, fold_dir):

    _, test_loader = make_loader(test_samples, shuffle=False, device=device, batch_size=1)

    all_true, all_pred = [], []
    model.eval()

    with torch.no_grad():

        for sample, (X, y) in zip(test_samples, test_loader):
            X = X.to(device, non_blocking=True)

            logits = model(X)
            prob = torch.softmax(logits, dim=1)[0].cpu().numpy()
            pred = prob.argmax(0).astype(np.uint8)
            labels = y[0].numpy().astype(np.int64)

            fig, ax = plt.subplots(1, 3, figsize=(12, 4))
            ax[0].imshow(labels, vmin=0, vmax=2)
            ax[0].set_title("True IHC")
            ax[1].imshow(pred, vmin=0, vmax=2)
            ax[1].set_title("Raman prediction")
            ax[2].imshow(prob.max(axis=0), vmin=0, vmax=1)
            ax[2].set_title("Confidence")
            for a in ax:
                a.axis("off")
            plt.tight_layout()
            plt.savefig(os.path.join(fold_dir, f"{sample['patient_id']}__FOV_{sample['fov_id']}.png"), dpi=200)
            plt.close()

            np.savez_compressed(
                os.path.join(
                    fold_dir,
                    f"{sample['patient_id']}__FOV_{sample['fov_id']}_prediction.npz"
                ),
                labels=labels,
                pred=pred,
                prob=prob
            )

            all_true.append(labels.ravel())
            all_pred.append(pred.ravel())

    return np.concatenate(all_true), np.concatenate(all_pred)

# ============================================================
# CONDITIONAL PHENOTYPE METRICS
# ============================================================

def _conditional_metrics(y_true, score):
    """Binary retained-vs-loss task, assuming the pixel is phenotype tissue."""
    y_pred = (score >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    try:
        auc = roc_auc_score(y_true, score)
    except ValueError:
        auc = np.nan

    return {
        "n_pixels": len(y_true),
        "n_retained": int((y_true == 0).sum()),
        "n_loss": int((y_true == 1).sum()),
        "conditional_roc_auc": auc,
        "conditional_balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "conditional_accuracy": accuracy_score(y_true, y_pred),
        "conditional_macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "sensitivity_loss": tp / (tp + fn) if tp + fn else np.nan,
        "specificity_retained": tn / (tn + fp) if tn + fp else np.nan,
    }


def export_conditional_metrics(results_dir):
    """
    Rebuild conditional retained-vs-loss performance from saved held-out NPZ files.
    No model retraining is needed.
    """
    results_dir = Path(results_dir)
    summary_path = results_dir / "lopo_summary.csv"

    if not summary_path.exists():
        return

    completed = set(pd.read_csv(summary_path)["test_patient"].astype(str))

    fov_rows = []
    patient_data = {}

    for path in sorted(results_dir.rglob("*_prediction.npz")):
        stem = path.stem

        if "__FOV_" not in stem:
            continue

        patient, fov = stem.split("__FOV_", 1)
        fov = fov.replace("_prediction", "")

        if patient not in completed:
            continue

        data = np.load(path)
        labels, prob = data["labels"], data["prob"]

        mask = np.isin(labels, [1, 2])

        if not mask.any():
            continue

        # binary ground truth: retained=0, loss=1
        y_true = (labels[mask] == 1).astype(np.uint8)

        # P(loss | loss or retained)
        p_loss = prob[1][mask]
        p_retained = prob[2][mask]
        score = p_loss / (p_loss + p_retained + 1e-12)

        fov_rows.append({
            "patient": patient,
            "fov": fov,
            "file": path.name,
            **_conditional_metrics(y_true, score),
        })

        patient_data.setdefault(patient, {"y": [], "score": []})
        patient_data[patient]["y"].append(y_true)
        patient_data[patient]["score"].append(score)

    if not fov_rows:
        return

    per_fov = pd.DataFrame(fov_rows)

    # One metric value per held-out patient
    patient_rows = []

    for patient in sorted(patient_data):
        y = np.concatenate(patient_data[patient]["y"])
        score = np.concatenate(patient_data[patient]["score"])

        patient_rows.append({
            "patient": patient,
            **_conditional_metrics(y, score),
        })

    per_patient = pd.DataFrame(patient_rows)

    metrics = [
        "conditional_roc_auc",
        "conditional_balanced_accuracy",
        "conditional_accuracy",
        "conditional_macro_f1",
        "sensitivity_loss",
        "specificity_retained",
    ]

    summary_rows = []

    for metric in metrics:
        x = per_patient[metric].dropna()

        summary_rows.append({
            "metric": metric,
            "n_patients": len(x),
            "mean": x.mean(),
            "sd": x.std(),
            "median": x.median(),
            "q1": x.quantile(0.25),
            "q3": x.quantile(0.75),
        })

    cohort_summary = pd.DataFrame(summary_rows)

    # Pooled conditional confusion matrix
    y_all = np.concatenate([
        np.concatenate(patient_data[p]["y"])
        for p in sorted(patient_data)
    ])

    score_all = np.concatenate([
        np.concatenate(patient_data[p]["score"])
        for p in sorted(patient_data)
    ])

    pred_all = (score_all >= 0.5).astype(int)

    cm = confusion_matrix(y_all, pred_all, labels=[0, 1])
    cm_pct = cm / cm.sum(axis=1, keepdims=True)

    names = ["True retained", "True loss"]
    columns = ["Pred retained", "Pred loss"]

    output_path = results_dir / "conditional_phenotype_metrics.xlsx"

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        per_fov.to_excel(writer, sheet_name="per_fov", index=False)
        per_patient.to_excel(writer, sheet_name="per_patient", index=False)
        cohort_summary.to_excel(writer, sheet_name="cohort_summary", index=False)
        pd.DataFrame(cm, index=names, columns=columns).to_excel(writer, sheet_name="confusion_counts")
        pd.DataFrame(cm_pct, index=names, columns=columns).to_excel(writer, sheet_name="confusion_percent")

    print(f"Conditional phenotype metrics saved to: {output_path}")


# ============================================================
# MAIN - PATIENT-LEVEL LOPO
# ============================================================

def main():

    set_seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    patient_ids = sorted(set(s["patient_id"] for s in samples))

    print(f"Device: {device}")
    print(f"Model: {MODEL_NAME}")
    print(f"Patients: {len(patient_ids)} | FOVs: {len(samples)}")

    summary_path = os.path.join(RESULTS_DIR, "lopo_summary.csv")

    if os.path.exists(summary_path):
        summary_df = pd.read_csv(summary_path)
        summary = summary_df.to_dict("records")
        completed_patients = set(summary_df["test_patient"].astype(str))
        print(f"Resuming run: {len(completed_patients)} patients already completed.")
    else:
        summary = []
        completed_patients = set()

    for fold_idx, test_patient in enumerate(patient_ids):

        if test_patient in completed_patients:
            print(f"Skipping {test_patient}: already completed.")
            continue

        print("\n" + "=" * 70)
        print(f"FOLD {fold_idx + 1}/{len(patient_ids)} | TEST: {test_patient}")
        print("=" * 70)

        # ---------- PATIENT-LEVEL SPLIT ----------
        remaining = [p for p in patient_ids if p != test_patient]

        rng = np.random.default_rng(SEED + fold_idx)
        val_patient = rng.choice(remaining)

        train_patients = [p for p in remaining if p != val_patient]

        train_samples = [s for s in samples if s["patient_id"] in train_patients]
        val_samples = [s for s in samples if s["patient_id"] == val_patient]
        test_samples = [s for s in samples if s["patient_id"] == test_patient]

        print(f"Train: {len(train_patients)} patients / {len(train_samples)} FOVs")
        print(f"Val:   {val_patient} / {len(val_samples)} FOVs")
        print(f"Test:  {test_patient} / {len(test_samples)} FOVs")

        # ---------- LOADERS ----------
        train_dataset, train_loader = make_loader(
            train_samples, shuffle=True, device=device, batch_size=BATCH_SIZE
        )

        _, val_loader = make_loader(
            val_samples, shuffle=False, device=device, batch_size=1
        )

        n_bands = train_dataset[0][0].shape[0]

        # ---------- MODEL ----------
        set_seed(SEED + fold_idx)
        model = build_model(MODEL_NAME, n_bands).to(device)

        # ---------- LOSS ----------
        counts, weights = get_class_weights(train_samples)

        print("Class counts:", counts.numpy())
        print("Class weights:", weights.numpy())

        loss_fn = torch.nn.CrossEntropyLoss(weight=weights.to(device))

        # ---------- TRAIN ----------
        model, history, best_epoch, best_val = train_model(
            model, train_loader, val_loader, loss_fn, device
        )

        # ---------- OUTPUT FOLDER ----------
        fold_dir = os.path.join(
            RESULTS_DIR,
            f"fold_{fold_idx:02d}_{test_patient}"
        )

        os.makedirs(fold_dir, exist_ok=True)

        history.to_csv(
            os.path.join(fold_dir, "training_history.csv"),
            index=False
        )

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_name": MODEL_NAME,
                "test_patient": test_patient,
                "val_patient": val_patient,
                "best_epoch": best_epoch,
                "best_val_loss": best_val,
                "class_weights": weights.numpy()
            },
            os.path.join(fold_dir, "best_model.pt")
        )

        # ---------- TEST ----------
        y_true, y_pred = test_model(model, test_samples, device, fold_dir)

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
        ba = balanced_accuracy_score(y_true, y_pred)
        macro_f1 = f1_score(y_true, y_pred, average="macro")

        print("\nConfusion matrix:")
        print(cm)

        print(classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            target_names=["Background", "Loss", "Retained"],
            digits=3,
            zero_division=0
        ))

        print(f"Strict pixel BA:       {ba:.4f}")
        print(f"Strict pixel macro F1: {macro_f1:.4f}")

        np.save(
            os.path.join(fold_dir, "strict_confusion_matrix.npy"),
            cm
        )

        summary.append({
            "fold": fold_idx,
            "test_patient": test_patient,
            "val_patient": val_patient,
            "n_test_fovs": len(test_samples),
            "best_epoch": best_epoch,
            "best_val_loss": best_val,
            "strict_balanced_accuracy": ba,
            "strict_macro_f1": macro_f1
        })

        # Save after every fold, so results survive interruptions
        pd.DataFrame(summary).to_csv(
            os.path.join(RESULTS_DIR, "lopo_summary.csv"),
            index=False
        )
        export_conditional_metrics(RESULTS_DIR)

        del model, train_dataset, train_loader, val_loader

        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ---------- FINAL ----------
    summary = pd.DataFrame(summary)
    export_conditional_metrics(RESULTS_DIR)

    print("\n" + "=" * 70)
    print("LOPO COMPLETE")
    print("=" * 70)

    print(summary[
        ["test_patient", "best_epoch",
         "strict_balanced_accuracy", "strict_macro_f1"]
    ])

    print(f"\nMean strict BA:       {summary['strict_balanced_accuracy'].mean():.4f}")
    print(f"Mean strict macro F1: {summary['strict_macro_f1'].mean():.4f}")
    print()


if __name__ == "__main__":
    main()
