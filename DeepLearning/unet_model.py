from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler, WeightedRandomSampler

from MachineLearning.BaseMLModel import BaseMLModel
from MachineLearning.patient_aggregation import build_patient_level_scores_from_probs
from Utils.sequence_data import SequenceStandardizer
from .unet1d import ClinicalUNet1D, UNet1DConfig


@dataclass(frozen=True)
class UNetTrainingConfig:
    batch_size: int = 512
    max_epochs: int = 30
    patience: int = 6
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    num_workers: int = 0
    random_state: int = 42
    use_pos_weight: bool = True
    pos_weight_strategy: str = "sqrt"
    max_pos_weight: float = 10.0
    sampling_strategy: str = "balanced"
    max_windows_per_patient_per_epoch: Optional[int] = None
    train_window_stride: int = 1
    input_mask_probability: float = 0.0
    input_noise_std: float = 0.0
    loss_type: str = "bce"
    focal_gamma: float = 2.0
    use_mixed_precision: bool = True
    max_batches_per_epoch: Optional[int] = None
    max_validation_batches: Optional[int] = None
    validation_metric: str = "patient_auprc"
    lr_scheduler_factor: float = 0.5
    lr_scheduler_patience: int = 2
    min_learning_rate: float = 1e-5


class SequenceWindowDataset(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        Y: Optional[np.ndarray] = None,
        scaler: Optional[SequenceStandardizer] = None,
        augment: bool = False,
        input_mask_probability: float = 0.0,
        input_noise_std: float = 0.0,
    ):
        self.X = X
        self.Y = Y
        self.scaler = scaler
        self.augment = augment
        self.input_mask_probability = input_mask_probability
        self.input_noise_std = input_noise_std

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int):
        x = np.array(self.X[idx], dtype=np.float32, copy=True)
        if self.scaler is not None:
            x = self.scaler.transform(x[np.newaxis, :, :])[0].astype(np.float32, copy=False)

        if self.augment:
            if self.input_noise_std > 0:
                noise = np.random.normal(0.0, self.input_noise_std, size=x.shape).astype(np.float32)
                x = x + noise
            if self.input_mask_probability > 0:
                mask = np.random.random(size=x.shape) < self.input_mask_probability
                x = x.copy()
                x[mask] = 0.0

        if self.Y is None:
            return torch.from_numpy(x)

        y = np.float32(self.Y[idx])
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)


class PatientLimitedWindowSampler(Sampler[int]):
    def __init__(
        self,
        group_patient_ids: np.ndarray,
        max_windows_per_patient: Optional[int],
        window_stride: int,
        random_state: int,
    ):
        self.group_patient_ids = np.asarray(group_patient_ids)
        self.max_windows_per_patient = max_windows_per_patient
        self.window_stride = max(1, int(window_stride))
        self.random_state = int(random_state)
        self.epoch = 0

        self.patient_to_indices: dict[int, np.ndarray] = {}
        for patient_id in np.unique(self.group_patient_ids):
            self.patient_to_indices[int(patient_id)] = np.flatnonzero(self.group_patient_ids == patient_id)
        self.patient_ids = np.asarray(list(self.patient_to_indices.keys()), dtype=np.int64)

    def __iter__(self):
        rng = np.random.default_rng(self.random_state + self.epoch)
        self.epoch += 1

        sampled_indices = []
        patient_order = rng.permutation(self.patient_ids)
        for patient_id in patient_order:
            indices = self.patient_to_indices[int(patient_id)]
            if self.window_stride > 1 and len(indices) > 1:
                offset = int(rng.integers(0, min(self.window_stride, len(indices))))
                indices = indices[offset::self.window_stride]

            if self.max_windows_per_patient is not None and len(indices) > self.max_windows_per_patient:
                indices = rng.choice(indices, size=self.max_windows_per_patient, replace=False)

            sampled_indices.extend(np.asarray(indices, dtype=np.int64).tolist())

        rng.shuffle(sampled_indices)
        return iter(sampled_indices)

    def __len__(self) -> int:
        total = 0
        for indices in self.patient_to_indices.values():
            count = len(indices[:: self.window_stride])
            if self.max_windows_per_patient is not None:
                count = min(count, self.max_windows_per_patient)
            total += count
        return total


class UNetModel(BaseMLModel):
    def __init__(
        self,
        model_config: UNet1DConfig,
        training_config: Optional[UNetTrainingConfig] = None,
        scaler: Optional[SequenceStandardizer] = None,
        threshold: float = 0.5,
        device: str = "auto",
    ):
        self.model_config = model_config
        self.training_config = training_config or UNetTrainingConfig()
        self.scaler = scaler
        self.threshold = threshold
        self.device = self._resolve_device(device)

        torch.manual_seed(self.training_config.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.training_config.random_state)

        self.network = ClinicalUNet1D(model_config).to(self.device)
        self.model = self.network
        self.history: list[dict[str, float]] = []

    def _resolve_device(self, device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def _make_loader(
        self,
        X: np.ndarray,
        Y: Optional[np.ndarray],
        shuffle: bool,
        group_patient_ids: Optional[np.ndarray] = None,
        augment: bool = False,
    ) -> DataLoader:
        dataset = SequenceWindowDataset(
            X,
            Y,
            scaler=self.scaler,
            augment=augment,
            input_mask_probability=self.training_config.input_mask_probability,
            input_noise_std=self.training_config.input_noise_std,
        )
        sampler = None
        if (
            Y is not None
            and shuffle
            and self.training_config.sampling_strategy == "patient_limited"
            and group_patient_ids is not None
        ):
            sampler = PatientLimitedWindowSampler(
                group_patient_ids=group_patient_ids,
                max_windows_per_patient=self.training_config.max_windows_per_patient_per_epoch,
                window_stride=self.training_config.train_window_stride,
                random_state=self.training_config.random_state,
            )
            shuffle = False
        elif Y is not None and shuffle and self.training_config.sampling_strategy == "balanced":
            labels = np.asarray(Y).astype(np.int64)
            class_counts = np.bincount(labels, minlength=2).astype(np.float64)
            if np.all(class_counts > 0):
                class_weights = 1.0 / class_counts
                sample_weights = class_weights[labels]
                generator = torch.Generator()
                generator.manual_seed(self.training_config.random_state)
                sampler = WeightedRandomSampler(
                    weights=torch.as_tensor(sample_weights, dtype=torch.double),
                    num_samples=len(sample_weights),
                    replacement=True,
                    generator=generator,
                )
                shuffle = False

        return DataLoader(
            dataset,
            batch_size=self.training_config.batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=self.training_config.num_workers,
            pin_memory=self.device.type == "cuda",
        )

    def _pos_weight(self, Y_train: np.ndarray) -> torch.Tensor:
        if not self.training_config.use_pos_weight:
            return torch.tensor(1.0, dtype=torch.float32, device=self.device)

        positive_count = int(np.count_nonzero(Y_train))
        negative_count = int(len(Y_train) - positive_count)
        if positive_count == 0:
            raise ValueError("Y_train has no positive labels; cannot compute U-Net pos_weight")

        ratio = negative_count / positive_count
        strategy = self.training_config.pos_weight_strategy
        if strategy == "none":
            value = 1.0
        elif strategy == "ratio":
            value = ratio
        elif strategy == "sqrt":
            value = float(np.sqrt(ratio))
        elif strategy == "capped_ratio":
            value = min(ratio, self.training_config.max_pos_weight)
        else:
            raise ValueError(
                "pos_weight_strategy must be one of: none, ratio, sqrt, capped_ratio; "
                f"got {strategy!r}"
            )

        value = min(float(value), float(self.training_config.max_pos_weight))
        return torch.tensor(value, dtype=torch.float32, device=self.device)

    def _compute_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        pos_weight: torch.Tensor,
    ) -> torch.Tensor:
        loss_type = self.training_config.loss_type
        if loss_type == "bce":
            return nn.functional.binary_cross_entropy_with_logits(
                logits,
                targets,
                pos_weight=pos_weight,
            )
        if loss_type == "focal":
            bce = nn.functional.binary_cross_entropy_with_logits(
                logits,
                targets,
                pos_weight=pos_weight,
                reduction="none",
            )
            pt = torch.exp(-bce)
            focal_weight = (1.0 - pt).pow(self.training_config.focal_gamma)
            return (focal_weight * bce).mean()
        raise ValueError("loss_type must be either 'bce' or 'focal'")

    def _validation_score(
        self,
        val_probs: np.ndarray,
        Y_val: np.ndarray,
        group_patient_ids_val: Optional[np.ndarray],
        consecutive_windows: int,
    ) -> tuple[float, str]:
        metric = self.training_config.validation_metric
        if metric == "window_auprc":
            if np.unique(Y_val).size < 2:
                return float("-inf"), "window_auprc"
            return float(average_precision_score(Y_val, val_probs)), "window_auprc"

        if metric == "patient_auprc":
            if group_patient_ids_val is None:
                raise ValueError("patient_auprc validation requires group_patient_ids_val")
            _, y_true_patient, y_score_patient = build_patient_level_scores_from_probs(
                Y=Y_val,
                group_patient_ids=group_patient_ids_val,
                probs=val_probs,
                consecutive_windows=consecutive_windows,
            )
            if np.unique(y_true_patient).size < 2:
                return float("-inf"), "patient_auprc"
            return float(average_precision_score(y_true_patient, y_score_patient)), "patient_auprc"

        raise ValueError("validation_metric must be either 'window_auprc' or 'patient_auprc'")

    def train(
        self,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        Y_val: Optional[np.ndarray] = None,
        group_patient_ids_train: Optional[np.ndarray] = None,
        group_patient_ids_val: Optional[np.ndarray] = None,
        consecutive_windows: int = 3,
    ):
        train_loader = self._make_loader(
            X_train,
            Y_train,
            shuffle=True,
            group_patient_ids=group_patient_ids_train,
            augment=True,
        )
        optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=self.training_config.learning_rate,
            weight_decay=self.training_config.weight_decay,
        )
        pos_weight = self._pos_weight(Y_train)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=self.training_config.lr_scheduler_factor,
            patience=self.training_config.lr_scheduler_patience,
            min_lr=self.training_config.min_learning_rate,
        )
        use_amp = self.training_config.use_mixed_precision and self.device.type == "cuda"
        grad_scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_state = None
        best_score = float("-inf")
        epochs_without_improvement = 0

        for epoch in range(1, self.training_config.max_epochs + 1):
            self.network.train()
            running_loss = 0.0
            batches_seen = 0

            for batch_idx, (x_batch, y_batch) in enumerate(train_loader, start=1):
                x_batch = x_batch.to(self.device, non_blocking=True)
                y_batch = y_batch.to(self.device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = self.network(x_batch)
                    loss = self._compute_loss(logits, y_batch, pos_weight)

                grad_scaler.scale(loss).backward()
                grad_scaler.step(optimizer)
                grad_scaler.update()

                running_loss += float(loss.detach().cpu())
                batches_seen += 1

                if (
                    self.training_config.max_batches_per_epoch is not None
                    and batch_idx >= self.training_config.max_batches_per_epoch
                ):
                    break

            train_loss = running_loss / max(batches_seen, 1)
            epoch_metrics = {"epoch": float(epoch), "train_loss": float(train_loss)}

            if X_val is not None and Y_val is not None:
                val_probs = self.predict_positive_probabilities(
                    X_val,
                    max_batches=self.training_config.max_validation_batches,
                )
                y_val_for_score = Y_val
                group_ids_for_score = group_patient_ids_val
                if self.training_config.max_validation_batches is not None:
                    max_rows = min(
                        len(Y_val),
                        self.training_config.max_validation_batches * self.training_config.batch_size,
                    )
                    y_val_for_score = Y_val[:max_rows]
                    if group_patient_ids_val is not None:
                        group_ids_for_score = group_patient_ids_val[:max_rows]

                val_score, metric_name = self._validation_score(
                    val_probs=val_probs,
                    Y_val=y_val_for_score,
                    group_patient_ids_val=group_ids_for_score,
                    consecutive_windows=consecutive_windows,
                )
                scheduler.step(val_score)
                epoch_metrics[metric_name] = val_score
                epoch_metrics["learning_rate"] = float(optimizer.param_groups[0]["lr"])
                print(
                    f"U-Net epoch {epoch}/{self.training_config.max_epochs} "
                    f"| train_loss={train_loss:.5f} | {metric_name}={val_score:.5f} "
                    f"| lr={optimizer.param_groups[0]['lr']:.2e}"
                )

                if val_score > best_score:
                    best_score = val_score
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in self.network.state_dict().items()
                    }
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1

                self.history.append(epoch_metrics)
                if epochs_without_improvement >= self.training_config.patience:
                    print(f"Early stopping U-Net after {epoch} epochs")
                    break
            else:
                print(f"U-Net epoch {epoch}/{self.training_config.max_epochs} | train_loss={train_loss:.5f}")
                self.history.append(epoch_metrics)

        if best_state is not None:
            self.network.load_state_dict(best_state)

        return self.history

    def predict_positive_probabilities(
        self,
        X: np.ndarray,
        max_batches: Optional[int] = None,
    ) -> np.ndarray:
        self.network.eval()
        loader = self._make_loader(X, Y=None, shuffle=False)
        probs = []

        with torch.no_grad():
            for batch_idx, x_batch in enumerate(loader, start=1):
                x_batch = x_batch.to(self.device, non_blocking=True)
                logits = self.network(x_batch)
                batch_probs = torch.sigmoid(logits).detach().cpu().numpy()
                probs.append(batch_probs.astype(np.float32))
                if max_batches is not None and batch_idx >= max_batches:
                    break

        return np.concatenate(probs, axis=0)

    def predict_probabilities(self, X: np.ndarray) -> np.ndarray:
        positive_probs = self.predict_positive_probabilities(X)
        negative_probs = 1.0 - positive_probs
        return np.column_stack([negative_probs, positive_probs]).astype(np.float32)

    def extract_embeddings(self, X: np.ndarray) -> np.ndarray:
        self.network.eval()
        loader = self._make_loader(X, Y=None, shuffle=False)
        embeddings = []

        with torch.no_grad():
            for x_batch in loader:
                x_batch = x_batch.to(self.device, non_blocking=True)
                _, batch_embeddings = self.network(x_batch, return_embedding=True)
                embeddings.append(batch_embeddings.detach().cpu().numpy().astype(np.float32))

        return np.concatenate(embeddings, axis=0)

    def save_checkpoint(self, path: str | Path) -> None:
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        checkpoint = {
            "model_state_dict": self.network.state_dict(),
            "model_config": asdict(self.model_config),
            "training_config": asdict(self.training_config),
            "threshold": float(self.threshold),
            "history": self.history,
            "scaler_mean": None if self.scaler is None else self.scaler.mean,
            "scaler_std": None if self.scaler is None else self.scaler.std,
            "scaler_mask_feature_index": None if self.scaler is None else self.scaler.mask_feature_index,
        }
        torch.save(checkpoint, output_path)
        manifest = {
            "checkpoint": str(output_path),
            "model_config": asdict(self.model_config),
            "training_config": asdict(self.training_config),
            "threshold": float(self.threshold),
            "best_history_row": max(
                self.history,
                key=lambda row: row.get(self.training_config.validation_metric, float("-inf")),
                default=None,
            ),
            "history": self.history,
        }
        output_path.with_suffix(".json").write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )

    def load_checkpoint(self, path: str | Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.network.load_state_dict(checkpoint["model_state_dict"])
        self.threshold = float(checkpoint.get("threshold", self.threshold))
        self.history = list(checkpoint.get("history", []))

        scaler_mean = checkpoint.get("scaler_mean")
        scaler_std = checkpoint.get("scaler_std")
        scaler_mask_feature_index = checkpoint.get("scaler_mask_feature_index")
        if scaler_mean is not None and scaler_std is not None:
            self.scaler = SequenceStandardizer(
                mean=np.asarray(scaler_mean, dtype=np.float32),
                std=np.asarray(scaler_std, dtype=np.float32),
                mask_feature_index=scaler_mask_feature_index,
            )

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "auto") -> "UNetModel":
        checkpoint_path = Path(path)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model_config = UNet1DConfig(**checkpoint["model_config"])
        training_config = UNetTrainingConfig(**checkpoint["training_config"])

        scaler = None
        scaler_mean = checkpoint.get("scaler_mean")
        scaler_std = checkpoint.get("scaler_std")
        scaler_mask_feature_index = checkpoint.get("scaler_mask_feature_index")
        if scaler_mean is not None and scaler_std is not None:
            scaler = SequenceStandardizer(
                mean=np.asarray(scaler_mean, dtype=np.float32),
                std=np.asarray(scaler_std, dtype=np.float32),
                mask_feature_index=scaler_mask_feature_index,
            )

        model = cls(
            model_config=model_config,
            training_config=training_config,
            scaler=scaler,
            threshold=float(checkpoint.get("threshold", 0.5)),
            device=device,
        )
        model.load_checkpoint(checkpoint_path)
        return model
