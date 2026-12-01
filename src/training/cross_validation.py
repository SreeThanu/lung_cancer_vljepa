"""
10-fold patient-grouped, class-stratified cross-validation for DenseNet121-3D.

Key invariants enforced here:
  - Splits are by patient_id (StratifiedGroupKFold), never by nodule. No patient
    appears in both train and val of the same fold.
  - Fold assignments are read from a saved CSV (generated once by
    scripts/make_folds.py) so every run and every model uses identical folds.
  - Zero-leakage assertion: after splitting, both sets of patient IDs are
    checked to be disjoint. Script aborts if any overlap is found.
  - All metrics are computed per fold from argmax predictions AND from
    raw probabilities (for AUC).
  - TTA is applied at val time using tta_predict() from the dataloader module.
  - Fold models are saved as checkpoints/densenet/fold_{k}.pth.
  - Pooled out-of-fold (OOF) predictions: each nodule is scored exactly once,
    by the model of the fold in which it was held out. Saved to oof_predictions.csv.
"""

import os
import pickle
import random
import sys
import time
import platform
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent.parent))

from src.models.baselines_3d import build_model
from src.utils.dataloader import LIDCNoduleDataset, build_dataloaders, tta_predict
from src.utils.device import get_device
from src.utils.paths import find_repo_root, get_data_dir


# ── Metrics helper ────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """
    Compute AUC, accuracy, sensitivity (recall), specificity, precision, F1.

    y_true: integer labels (0/1), shape (N,)
    y_prob: class-1 probability, shape (N,)
    """
    y_pred = (y_prob >= 0.5).astype(int)
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "auc":         float(roc_auc_score(y_true, y_prob)),
        "accuracy":    float(accuracy_score(y_true, y_pred)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(spec),
        "precision":   float(precision_score(y_true, y_pred, zero_division=0)),
        "f1":          float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "mcc":         float(matthews_corrcoef(y_true, y_pred)),
    }


# ── Warmup + step LR scheduler ───────────────────────────────────────────────

class WarmupStepLR(torch.optim.lr_scheduler.LambdaLR):
    def __init__(self, optimizer, warmup_epochs, step_size, gamma):

        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return (epoch + 1) / warmup_epochs
            steps_done = (epoch - warmup_epochs) // step_size
            return gamma ** steps_done

        super().__init__(optimizer, lr_lambda)


# ── Single-fold trainer ───────────────────────────────────────────────────────

def train_one_fold(
    cfg: dict,
    fold: int,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    device: torch.device,
    save_dir: Path,
) -> Dict:
    """
    Train one CV fold. Returns dict with val metrics and per-row probabilities.
    """
    # Seed weight initialisation and batch order per fold (augmentation RNG is
    # seeded separately in the dataset). Not bitwise-deterministic on GPU.
    fold_seed = int(cfg.get("project", {}).get("seed", 42)) + fold
    random.seed(fold_seed)
    np.random.seed(fold_seed)
    torch.manual_seed(fold_seed)
    torch.cuda.manual_seed_all(fold_seed)

    train_loader, val_loader = build_dataloaders(cfg, train_df, val_df)

    model = build_model(cfg)
    model = model.to(device)
    if cfg["training"].get("channels_last_3d", False) and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last_3d)

    train_cfg = cfg["training"]
    opt_cls = torch.optim.AdamW if train_cfg.get("optimizer", "adam").lower() == "adamw" else torch.optim.Adam
    optimizer = opt_cls(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg.get("weight_decay", 1e-4),
    )
    scheduler = WarmupStepLR(
        optimizer,
        warmup_epochs=train_cfg.get("warmup_epochs", 5),
        step_size=train_cfg.get("lr_step_size", 30),
        gamma=train_cfg.get("lr_gamma", 0.5),
    )

    criterion = nn.CrossEntropyLoss()
    use_amp   = train_cfg.get("amp", False) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if train_cfg.get("amp_dtype", "bfloat16") == "bfloat16" else torch.float16
    scaler    = torch.cuda.amp.GradScaler(enabled=(use_amp and amp_dtype == torch.float16))

    epochs             = train_cfg["epochs"]
    patience           = train_cfg.get("early_stopping_patience", 40)
    best_val_auc       = -1.0
    epochs_no_improve  = 0
    best_ckpt_path     = save_dir / f"fold_{fold}.pth"

    tta_transforms = cfg.get("tta_transforms", ["identity"]) if cfg.get("tta", False) else ["identity"]
    # Per-epoch validation (early stopping / checkpoint choice) may skip TTA to save time;
    # the final evaluation of the selected checkpoint always uses the full TTA set.
    epoch_tta = tta_transforms if cfg.get("tta_during_training", True) else ["identity"]

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_start = time.perf_counter()
    epochs_run = 0

    for epoch in range(epochs):
        epochs_run = epoch + 1
        # ── Train ─────────────────────────────────────────────
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            if cfg["training"].get("channels_last_3d", False) and device.type == "cuda":
                x = x.to(device=device, memory_format=torch.channels_last_3d)
            else:
                x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(x)
                loss   = criterion(logits, y)
            if use_amp and amp_dtype == torch.float16:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            total_loss += loss.item()

        scheduler.step()

        # ── Val (with TTA) ─────────────────────────────────────
        model.eval()
        all_probs  = []
        all_labels = []
        with torch.no_grad():
            for x, y in val_loader:
                probs = tta_predict(model, x, epoch_tta, device)
                all_probs.append(probs.cpu().numpy())
                all_labels.append(y.numpy())

        y_prob_all = np.concatenate(all_probs, axis=0)[:, 1]
        y_true_all = np.concatenate(all_labels, axis=0)
        val_auc    = float(roc_auc_score(y_true_all, y_prob_all))

        avg_loss = total_loss / max(len(train_loader), 1)
        print(f"  epoch {epoch+1:03d}/{epochs}  loss={avg_loss:.4f}  val_auc={val_auc:.4f}", flush=True)

        # ── Checkpoint best ────────────────────────────────────
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            epochs_no_improve = 0
            torch.save(
                {
                    "fold": fold,
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_auc": val_auc,
                },
                best_ckpt_path,
            )
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"  Early stop at epoch {epoch+1} (best AUC={best_val_auc:.4f})")
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_seconds = time.perf_counter() - t_start

    # ── Final eval from best checkpoint ───────────────────────
    ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_probs  = []
    all_labels = []
    with torch.no_grad():
        for x, y in val_loader:
            probs = tta_predict(model, x, tta_transforms, device)
            all_probs.append(probs.cpu().numpy())
            all_labels.append(y.numpy())

    y_prob_all = np.concatenate(all_probs, axis=0)[:, 1]
    y_true_all = np.concatenate(all_labels, axis=0)

    metrics = compute_metrics(y_true_all, y_prob_all)
    metrics["best_epoch"] = int(ckpt["epoch"])
    metrics["epochs_run"] = int(epochs_run)
    metrics["train_seconds"] = float(train_seconds)
    metrics["seconds_per_epoch"] = float(train_seconds / max(epochs_run, 1))

    print(f"  [fold {fold}] AUC={metrics['auc']:.4f}  acc={metrics['accuracy']:.4f}  "
          f"sens={metrics['sensitivity']:.4f}  spec={metrics['specificity']:.4f}  "
          f"f1={metrics['f1']:.4f}  mcc={metrics['mcc']:.4f}  "
          f"time={train_seconds/60:.1f} min over {epochs_run} epochs")

    return {
        "metrics": metrics,
        "y_prob":  y_prob_all,
        "y_true":  y_true_all,
    }


# ── Main CV runner ────────────────────────────────────────────────────────────

def run_cross_validation(cfg: dict) -> Dict:
    """
    10-fold patient-grouped CV.

    Returns dict with per-fold metrics, ensemble metrics, and paths to fold checkpoints.
    """
    repo     = find_repo_root()
    data_dir = get_data_dir(repo)
    labels_path = data_dir / cfg["data"]["labels_csv"]

    df = pd.read_csv(labels_path)
    required_cols = {"patient_id", "nodule_id", "label"}
    missing_cols  = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"labels_v2.csv missing columns: {missing_cols}")

    device = get_device()
    if str(cfg.get("device", "cuda")).startswith("cuda") and device.type != "cuda":
        raise SystemExit("CUDA requested but not available - refusing to train on CPU.")

    n_folds  = cfg.get("cv_folds", 10)
    save_dir = repo / cfg["training"]["save_dir"]
    save_dir.mkdir(parents=True, exist_ok=True)

    # ── Fixed fold assignments (never regenerated at run time) ─────────
    folds_path = data_dir / cfg["data"].get("folds_csv", "processed/folds_v2_stratified.csv")
    if not folds_path.exists():
        raise FileNotFoundError(
            f"{folds_path} not found. Generate it once with scripts/make_folds.py "
            f"and commit it; folds are not regenerated at run time.")
    folds_df = pd.read_csv(folds_path)
    df = df.merge(folds_df[["nodule_id", "fold"]], on="nodule_id", how="left", validate="one_to_one")
    if df["fold"].isna().any():
        raise ValueError(f"{int(df['fold'].isna().sum())} nodules have no fold in {folds_path}")
    df["fold"] = df["fold"].astype(int)
    n_folds = int(df["fold"].nunique())
    print(f"Folds loaded from {folds_path} ({n_folds} folds)")

    run_info = {
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else device.type,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "batch_size": cfg["training"].get("batch_size"),
    }
    print(f"Run info: {run_info}")

    fold_results: List[Dict] = []
    # Pooled out-of-fold predictions, in original df order
    oof_probs  = np.zeros(len(df))
    oof_filled = np.zeros(len(df), dtype=bool)

    for fold in range(1, n_folds + 1):
        val_idx   = np.where(df["fold"].values == fold)[0]
        train_idx = np.where(df["fold"].values != fold)[0]
        print(f"\n{'='*60}")
        print(f"FOLD {fold}/{n_folds}")
        print(f"{'='*60}")

        train_df = df.iloc[train_idx].copy()
        val_df   = df.iloc[val_idx].copy()

        # ── Zero-leakage assertion ─────────────────────────────
        train_patients = set(train_df["patient_id"].unique())
        val_patients   = set(val_df["patient_id"].unique())
        overlap = train_patients & val_patients
        assert len(overlap) == 0, (
            f"LEAKAGE DETECTED in fold {fold}: "
            f"{len(overlap)} patient(s) in both train and val — {list(overlap)[:5]}"
        )
        print(f"  train: {len(train_df)} nodules / {len(train_patients)} patients")
        print(f"  val  : {len(val_df)} nodules  / {len(val_patients)} patients  "
              f"(malignant {int(val_df['label'].sum())} / benign {int((val_df['label'] == 0).sum())})")

        # Resume: a fold whose result was saved by an earlier (crashed) attempt is not retrained
        result_path = save_dir / f"fold_{fold}_result.pkl"
        if result_path.exists():
            with open(result_path, "rb") as fh:
                result = pickle.load(fh)
            mt = result["metrics"]
            print(f"  [fold {fold}] resumed from {result_path.name}: AUC={mt['auc']:.4f}  "
                  f"acc={mt['accuracy']:.4f}  mcc={mt['mcc']:.4f}  "
                  f"time={mt['train_seconds']/60:.1f} min over {mt['epochs_run']} epochs", flush=True)
        else:
            result = train_one_fold(cfg, fold, train_df, val_df, device, save_dir)
            tmp_path = result_path.with_suffix(".tmp")
            with open(tmp_path, "wb") as fh:
                pickle.dump(result, fh)
            os.replace(tmp_path, result_path)   # atomic: a crash never leaves a half-written result
        fold_results.append(result)

        # Image-label link check: loader order must match the label table order
        assert np.array_equal(result["y_true"], val_df["label"].values), (
            f"Fold {fold}: val loader labels do not match labels table order — "
            f"OOF predictions would be misaligned (is the val loader shuffling?)")
        oof_probs[val_idx]  = result["y_prob"]
        oof_filled[val_idx] = True

    # ── Summary ────────────────────────────────────────────────
    metric_keys = ["auc", "accuracy", "balanced_accuracy", "sensitivity",
                   "specificity", "precision", "f1", "mcc"]
    print(f"\n{'='*60}")
    print("CROSS-VALIDATION SUMMARY")
    print(f"{'='*60}")
    for key in metric_keys:
        vals = [r["metrics"][key] for r in fold_results]
        print(f"  {key:<18} {np.mean(vals):.4f} ± {np.std(vals, ddof=1):.4f}  (SD, ddof=1)")
    total_s = sum(r["metrics"]["train_seconds"] for r in fold_results)
    total_ep = sum(r["metrics"]["epochs_run"] for r in fold_results)
    print(f"  total training time: {total_s/3600:.2f} h over {total_ep} epochs "
          f"({total_s/total_ep:.1f} s/epoch) on {run_info['gpu']}")

    # ── Pooled out-of-fold metrics ─────────────────────────────
    assert oof_filled.all(), "Not all nodules received a prediction — check fold coverage."
    y_true_all = df["label"].values
    pooled_metrics = compute_metrics(y_true_all, oof_probs)
    print(f"\nPooled out-of-fold (each nodule scored once, by the model of its held-out fold):")
    for key in metric_keys:
        print(f"  {key:<18} {pooled_metrics[key]:.4f}")
    print(f"{'='*60}")

    # ── Save fold summary CSV ──────────────────────────────────
    rows = []
    for i, r in enumerate(fold_results, start=1):
        row = {"fold": i}
        row.update(r["metrics"])
        rows.append(row)
    summary_df = pd.DataFrame(rows)
    summary_path = save_dir / "cv_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\nFold summary saved → {summary_path}")

    oof_df = df[["patient_id", "nodule_id", "label", "fold"]].copy()
    oof_df["prob_malignant"] = oof_probs
    oof_path = save_dir / "oof_predictions.csv"
    oof_df.to_csv(oof_path, index=False)
    print(f"OOF predictions saved → {oof_path}")

    return {
        "fold_results":      fold_results,
        "pooled_metrics":    pooled_metrics,
        "oof_probs":         oof_probs,
        "fold_summary_path": summary_path,
        "oof_path":          oof_path,
        "run_info":          run_info,
    }


# ── CLI entry point ───────────────────────────────────────────────────────────

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/densenet_config.yaml",
                    help="e.g. configs/resnet18_config.yaml or configs/vit3d_config.yaml")
    args = ap.parse_args()
    repo     = find_repo_root()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = repo / cfg_path
    print(f"Config: {cfg_path}")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    run_cross_validation(cfg)


if __name__ == "__main__":
    main()
