from __future__ import annotations

import argparse
import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from DeepLearning.unet1d import UNet1DClassifier
from MachineLearning.UNetEnsembleModel import UNetEmbeddingEnsembleModel
from MachineLearning.UNetModel import UNetModel
from MachineLearning.patient_aggregation import build_patient_level_scores_from_probs
from MachineLearning.RandomForestModel import RandomForestModel
from MachineLearning.XGBoostModel import XgBoostModel
from Utils.main_helper_functions import create_and_load_sequence_data, run_ml_pipeline


class SequenceWindowDataset(Dataset):
    def __init__(self, X_seq: np.ndarray, Y: np.ndarray, mean: np.ndarray, std: np.ndarray):
        self.X_seq = X_seq
        self.Y = Y.astype(np.float32, copy=False)
        self.mean = mean
        self.std = std

    def __len__(self) -> int:
        return self.X_seq.shape[0]

    def __getitem__(self, idx: int):
        x = (self.X_seq[idx] - self.mean) / self.std
        x_tensor = torch.from_numpy(x).float().transpose(0, 1)
        y_tensor = torch.tensor(self.Y[idx], dtype=torch.float32)
        return x_tensor, y_tensor


class FocalLossWithLogits(nn.Module):
    def __init__(
        self,
        alpha: Optional[float] = 0.25,
        gamma: float = 2.0,
        pos_weight: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            reduction="none",
            pos_weight=self.pos_weight,
        )
        probs = torch.sigmoid(logits)
        p_t = (probs * targets) + ((1.0 - probs) * (1.0 - targets))
        loss = bce * ((1.0 - p_t) ** self.gamma)

        if self.alpha is not None:
            alpha_t = (self.alpha * targets) + ((1.0 - self.alpha) * (1.0 - targets))
            loss = alpha_t * loss

        return loss.mean()


def _predict_probs(
    model: nn.Module,
    loader: DataLoader,
    device: str,
) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for x_batch, _ in loader:
            x_batch = x_batch.to(device)
            logits, _ = model(x_batch)
            batch_probs = torch.sigmoid(logits).cpu().numpy()
            probs.append(batch_probs)
    return np.concatenate(probs, axis=0)


def _patient_level_auroc(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    group_patient_ids: np.ndarray,
    consecutive_windows: int,
) -> Tuple[Optional[float], Optional[float]]:
    _, y_true_patient, y_score_patient = build_patient_level_scores_from_probs(
        y_true,
        group_patient_ids,
        y_probs,
        consecutive_windows,
    )
    if np.unique(y_true_patient).size < 2:
        return None, None
    return float(roc_auc_score(y_true_patient, y_score_patient)), float(
        average_precision_score(y_true_patient, y_score_patient)
    )


def train_unet_model(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    group_patient_ids_val: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    in_channels: int,
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 1e-3,
    patience: int = 6,
    base_channels: int = 32,
    depth: int = 3,
    dropout: float = 0.1,
    block_dropout: float = 0.0,
    use_residual: bool = False,
    dilation_growth: int = 1,
    loss_type: str = "bce",
    focal_alpha: Optional[float] = 0.25,
    focal_gamma: float = 2.0,
    use_weighted_sampler: bool = False,
    optimizer_name: str = "adamw",
    weight_decay: float = 1e-4,
    scheduler_patience: int = 2,
    scheduler_factor: float = 0.5,
    min_lr: float = 1e-6,
    gradient_clip_norm: Optional[float] = 1.0,
    use_amp: bool = True,
    consecutive_windows: int = 3,
    device: Optional[str] = None,
    checkpoint_path: str = "Results/unet/unet_best.pt",
) -> str:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)

    pos = float(np.count_nonzero(Y_train))
    neg = float(len(Y_train) - pos)
    if pos > 0:
        pos_weight = torch.tensor([neg / pos], device=device, dtype=torch.float32)
    else:
        pos_weight = torch.tensor([1.0], device=device, dtype=torch.float32)

    train_dataset = SequenceWindowDataset(X_train, Y_train, mean, std)
    val_dataset = SequenceWindowDataset(X_val, Y_val, mean, std)
    sampler = None
    if use_weighted_sampler:
        if pos > 0 and neg > 0:
            class_weights = np.array([1.0 / neg, 1.0 / pos], dtype=np.float64)
            sample_weights = class_weights[(Y_train > 0).astype(int)]
            sampler = WeightedRandomSampler(
                weights=torch.as_tensor(sample_weights, dtype=torch.double),
                num_samples=len(sample_weights),
                replacement=True,
            )
        else:
            print("Weighted sampler disabled because one class is missing in Y_train.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=0,
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    model = UNet1DClassifier(
        in_channels=in_channels,
        base_channels=base_channels,
        depth=depth,
        dropout=dropout,
        block_dropout=block_dropout,
        use_residual=use_residual,
        dilation_growth=dilation_growth,
    ).to(device)

    loss_type_normalized = loss_type.strip().lower()
    if loss_type_normalized == "bce":
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    elif loss_type_normalized == "focal":
        criterion = FocalLossWithLogits(
            alpha=focal_alpha,
            gamma=focal_gamma,
            pos_weight=pos_weight,
        )
    else:
        raise ValueError("loss_type must be one of: 'bce', 'focal'")

    optimizer_name_normalized = optimizer_name.strip().lower()
    if optimizer_name_normalized == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name_normalized == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError("optimizer_name must be one of: 'adam', 'adamw'")

    scheduler = None
    if scheduler_patience is not None and scheduler_patience > 0:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=scheduler_factor,
            patience=scheduler_patience,
            min_lr=min_lr,
        )

    use_amp = bool(use_amp and device.startswith("cuda"))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_score = -np.inf
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits, _ = model(x_batch)
                loss = criterion(logits, y_batch)

            scaler.scale(loss).backward()
            if gradient_clip_norm is not None:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * x_batch.size(0)

        val_probs = _predict_probs(model, val_loader, device)
        val_auroc, val_auprc = _patient_level_auroc(
            Y_val,
            val_probs,
            group_patient_ids_val,
            consecutive_windows,
        )
        if val_auroc is None:
            val_auroc = -np.inf

        if scheduler is not None:
            scheduler.step(val_auroc)

        if val_auroc > best_score:
            best_score = val_auroc
            best_state = {
                "model_state": model.state_dict(),
                "in_channels": in_channels,
                "base_channels": base_channels,
                "depth": depth,
                "dropout": dropout,
                "block_dropout": block_dropout,
                "use_residual": use_residual,
                "dilation_growth": dilation_growth,
            }
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        avg_loss = running_loss / max(1, len(train_dataset))
        print(
            f"Epoch {epoch}/{epochs} | loss={avg_loss:.5f} | "
            f"val_patient_auroc={val_auroc:.4f} | val_patient_auprc={val_auprc or 0:.4f}"
        )

        if epochs_no_improve >= patience:
            print("Early stopping triggered.")
            break

    if best_state is None:
        raise RuntimeError("U-Net training did not produce a valid checkpoint.")

    torch.save(best_state, checkpoint_path)
    print(f"Saved best U-Net checkpoint to {checkpoint_path}")
    return checkpoint_path


def run_unet_pipeline(
    data_dir: str,
    evaluation_flags: Optional[Dict] = None,
    consecutive_windows: int = 3,
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 1e-3,
    patience: int = 6,
    base_channels: int = 32,
    depth: int = 3,
    dropout: float = 0.1,
    block_dropout: float = 0.0,
    use_residual: bool = False,
    dilation_growth: int = 1,
    loss_type: str = "bce",
    focal_alpha: Optional[float] = 0.25,
    focal_gamma: float = 2.0,
    use_weighted_sampler: bool = False,
    optimizer_name: str = "adamw",
    weight_decay: float = 1e-4,
    scheduler_patience: int = 2,
    scheduler_factor: float = 0.5,
    min_lr: float = 1e-6,
    gradient_clip_norm: Optional[float] = 1.0,
    use_amp: bool = True,
    train_embedding_models: bool = False,
    ensemble_with_xgb: bool = False,
    ensemble_weight_unet: float = 0.5,
    run_tag: Optional[str] = None,
):
    (
        X_seq_train, Y_seq_train,
        X_seq_val, Y_seq_val,
        X_seq_test, Y_seq_test,
        group_train, group_val, group_test,
        (mean, std),
    ) = create_and_load_sequence_data(data_dir)

    in_channels = X_seq_train.shape[2]

    run_tag = run_tag.strip() if run_tag else None
    safe_tag = run_tag.replace(" ", "_") if run_tag else None
    checkpoint_path = os.path.join(
        data_dir,
        "Results",
        "unet",
        f"unet_{safe_tag}_best.pt" if safe_tag else "unet_best.pt",
    )

    checkpoint_path = train_unet_model(
        X_seq_train,
        Y_seq_train,
        X_seq_val,
        Y_seq_val,
        group_val,
        mean,
        std,
        in_channels,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        patience=patience,
        base_channels=base_channels,
        depth=depth,
        dropout=dropout,
        block_dropout=block_dropout,
        use_residual=use_residual,
        dilation_growth=dilation_growth,
        loss_type=loss_type,
        focal_alpha=focal_alpha,
        focal_gamma=focal_gamma,
        use_weighted_sampler=use_weighted_sampler,
        optimizer_name=optimizer_name,
        weight_decay=weight_decay,
        scheduler_patience=scheduler_patience,
        scheduler_factor=scheduler_factor,
        min_lr=min_lr,
        gradient_clip_norm=gradient_clip_norm,
        use_amp=use_amp,
        consecutive_windows=consecutive_windows,
        checkpoint_path=checkpoint_path,
    )

    unet = UNetModel(
        in_channels=in_channels,
        mean=mean,
        std=std,
        checkpoint_path=checkpoint_path,
        base_channels=base_channels,
        depth=depth,
        dropout=dropout,
        block_dropout=block_dropout,
        use_residual=use_residual,
        dilation_growth=dilation_growth,
    )

    unet.threshold = unet.find_optimal_threshold_patient_level(
        X_seq_val,
        Y_seq_val,
        group_val,
        consecutive_windows=consecutive_windows,
        target_recall=0.80,
    )

    eval_kwargs = dict(evaluation_flags or {})
    if eval_kwargs.get("calibration_method") is not None:
        eval_kwargs["X_calibration"] = X_seq_val
        eval_kwargs["Y_calibration"] = Y_seq_val

    model_display_name = "U-Net 1D"
    if run_tag:
        model_display_name = f"U-Net 1D ({run_tag})"
        if "reliability_plot_prefix" in eval_kwargs:
            eval_kwargs["reliability_plot_prefix"] = f"{eval_kwargs['reliability_plot_prefix']}_{safe_tag}"
        else:
            eval_kwargs["reliability_plot_prefix"] = safe_tag

    unet.evaluate(
        X_seq_test,
        Y_seq_test,
        group_test,
        consecutive_windows=consecutive_windows,
        model_display_name=model_display_name,
        **eval_kwargs,
    )

    xgb = None
    if train_embedding_models:
        X_emb_train = unet.extract_embeddings(X_seq_train)
        X_emb_val = unet.extract_embeddings(X_seq_val)
        X_emb_test = unet.extract_embeddings(X_seq_test)

        pos = int(np.count_nonzero(Y_seq_train))
        neg = int(len(Y_seq_train) - pos)
        if pos == 0:
            raise ValueError("Y_seq_train has no positive labels; cannot compute scale_pos_weight")
        scale_pos_weight = neg / pos

        xgb = XgBoostModel(scale_pos_weight=scale_pos_weight)
        rf = RandomForestModel()

        emb_eval_flags = dict(eval_kwargs or {})
        if emb_eval_flags.get("calibration_method") is not None:
            emb_eval_flags["X_calibration"] = X_emb_val
            emb_eval_flags["Y_calibration"] = Y_seq_val

        run_ml_pipeline(
            ml_model=xgb,
            X_train=X_emb_train,
            Y_train=Y_seq_train,
            X_val=X_emb_val,
            Y_val=Y_seq_val,
            X_test=X_emb_test,
            Y_test=Y_seq_test,
            group_patient_ids_train=group_train,
            group_patient_ids_val=group_val,
            group_patient_ids_test=group_test,
            train_model=True,
            evaluate_model=True,
            find_optimal_threshold_patient_level=True,
            find_optimnal_threshold_window_level=False,
            hyperparameter_tuning=False,
            hyperparameter_tuning_param_space=None,
            consecutive_windows_for_evaluation=consecutive_windows,
            evaluate_kwargs=emb_eval_flags,
        )

        run_ml_pipeline(
            ml_model=rf,
            X_train=X_emb_train,
            Y_train=Y_seq_train,
            X_val=X_emb_val,
            Y_val=Y_seq_val,
            X_test=X_emb_test,
            Y_test=Y_seq_test,
            group_patient_ids_train=group_train,
            group_patient_ids_val=group_val,
            group_patient_ids_test=group_test,
            train_model=True,
            evaluate_model=True,
            find_optimal_threshold_patient_level=True,
            find_optimnal_threshold_window_level=False,
            hyperparameter_tuning=False,
            hyperparameter_tuning_param_space=None,
            consecutive_windows_for_evaluation=consecutive_windows,
            evaluate_kwargs=emb_eval_flags,
        )

    if ensemble_with_xgb:
        if xgb is None:
            raise ValueError("ensemble_with_xgb requires train_embedding_models=True")

        ensemble = UNetEmbeddingEnsembleModel(
            unet_model=unet,
            tabular_model=xgb,
            unet_weight=ensemble_weight_unet,
        )

        ensemble.threshold = ensemble.find_optimal_threshold_patient_level(
            X_seq_val,
            Y_seq_val,
            group_val,
            consecutive_windows=consecutive_windows,
            target_recall=0.80,
        )

        ensemble_eval_flags = dict(eval_kwargs or {})
        if ensemble_eval_flags.get("calibration_method") is not None:
            ensemble_eval_flags["X_calibration"] = X_seq_val
            ensemble_eval_flags["Y_calibration"] = Y_seq_val

        ensemble_name = "U-Net + XGBoost Ensemble"
        if run_tag:
            ensemble_name = f"{ensemble_name} ({run_tag})"

        ensemble.evaluate(
            X_seq_test,
            Y_seq_test,
            group_test,
            consecutive_windows=consecutive_windows,
            model_display_name=ensemble_name,
            **ensemble_eval_flags,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate a 1D U-Net on sepsis windows.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--block-dropout", type=float, default=0.0)
    parser.add_argument("--use-residual", action="store_true")
    parser.add_argument("--dilation-growth", type=int, default=1)
    parser.add_argument("--loss-type", choices=("bce", "focal"), default="bce")
    parser.add_argument("--focal-alpha", type=float, default=0.25)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--use-weighted-sampler", action="store_true")
    parser.add_argument("--optimizer", choices=("adam", "adamw"), default="adamw")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--scheduler-patience", type=int, default=2)
    parser.add_argument("--scheduler-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--consecutive-windows", type=int, default=3)
    parser.add_argument("--train-embedding-models", action="store_true")
    parser.add_argument("--ensemble-with-xgb", action="store_true")
    parser.add_argument("--ensemble-weight-unet", type=float, default=0.5)
    parser.add_argument("--run-tag", type=str, default=None)
    args = parser.parse_args()

    data_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.dirname(data_dir)

    run_unet_pipeline(
        data_dir=data_dir,
        evaluation_flags={
            "show_window_level": True,
            "show_patient_level": True,
            "show_brier_score": True,
            "show_ece": True,
            "ece_bins": 15,
            "save_reliability_plots_flag": True,
            "reliability_plots_dir": os.path.join(data_dir, "Results", "reliability_plots"),
            "reliability_plot_prefix": "unet_eval",
            "compute_bootstrap_ci_flag": True,
            "bootstrap_metrics": ("auroc", "auprc", "brier", "ece"),
            "n_bootstrap": 1000,
            "confidence_level": 0.95,
            "bootstrap_random_state": 42,
            "compute_physionet_utility_flag": True,
            "compute_delong_flag": False,
            "calibration_method": "isotonic",
        },
        consecutive_windows=args.consecutive_windows,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        patience=args.patience,
        base_channels=args.base_channels,
        depth=args.depth,
        dropout=args.dropout,
        block_dropout=args.block_dropout,
        use_residual=args.use_residual,
        dilation_growth=args.dilation_growth,
        loss_type=args.loss_type,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
        use_weighted_sampler=args.use_weighted_sampler,
        optimizer_name=args.optimizer,
        weight_decay=args.weight_decay,
        scheduler_patience=args.scheduler_patience,
        scheduler_factor=args.scheduler_factor,
        min_lr=args.min_lr,
        gradient_clip_norm=args.gradient_clip_norm,
        use_amp=not args.no_amp,
        train_embedding_models=args.train_embedding_models,
        ensemble_with_xgb=args.ensemble_with_xgb,
        ensemble_weight_unet=args.ensemble_weight_unet,
        run_tag=args.run_tag,
    )
