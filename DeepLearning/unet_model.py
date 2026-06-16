from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from MachineLearning.AbstractMLModelClass import AbstractMLModel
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
    use_mixed_precision: bool = True
    max_batches_per_epoch: Optional[int] = None


class SequenceWindowDataset(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        Y: Optional[np.ndarray] = None,
        scaler: Optional[SequenceStandardizer] = None,
    ):
        self.X = X
        self.Y = Y
        self.scaler = scaler

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int):
        x = np.array(self.X[idx], dtype=np.float32, copy=True)
        if self.scaler is not None:
            x = self.scaler.transform(x[np.newaxis, :, :])[0].astype(np.float32, copy=False)

        if self.Y is None:
            return torch.from_numpy(x)

        y = np.float32(self.Y[idx])
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)


class UNetModel(AbstractMLModel):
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

    def _make_loader(self, X: np.ndarray, Y: Optional[np.ndarray], shuffle: bool) -> DataLoader:
        dataset = SequenceWindowDataset(X, Y, scaler=self.scaler)
        return DataLoader(
            dataset,
            batch_size=self.training_config.batch_size,
            shuffle=shuffle,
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

        return torch.tensor(negative_count / positive_count, dtype=torch.float32, device=self.device)

    def train(
        self,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        Y_val: Optional[np.ndarray] = None,
    ):
        train_loader = self._make_loader(X_train, Y_train, shuffle=True)
        optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=self.training_config.learning_rate,
            weight_decay=self.training_config.weight_decay,
        )
        criterion = nn.BCEWithLogitsLoss(pos_weight=self._pos_weight(Y_train))
        use_amp = self.training_config.use_mixed_precision and self.device.type == "cuda"
        grad_scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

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
                with torch.cuda.amp.autocast(enabled=use_amp):
                    logits = self.network(x_batch)
                    loss = criterion(logits, y_batch)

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
                val_probs = self.predict_positive_probabilities(X_val)
                if np.unique(Y_val).size >= 2:
                    val_score = float(average_precision_score(Y_val, val_probs))
                else:
                    val_score = float("-inf")
                epoch_metrics["val_auprc"] = val_score
                print(
                    f"U-Net epoch {epoch}/{self.training_config.max_epochs} "
                    f"| train_loss={train_loss:.5f} | val_auprc={val_score:.5f}"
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

                if epochs_without_improvement >= self.training_config.patience:
                    print(f"Early stopping U-Net after {epoch} epochs")
                    break
            else:
                print(f"U-Net epoch {epoch}/{self.training_config.max_epochs} | train_loss={train_loss:.5f}")

            self.history.append(epoch_metrics)

        if best_state is not None:
            self.network.load_state_dict(best_state)

        return self.history

    def predict_positive_probabilities(self, X: np.ndarray) -> np.ndarray:
        self.network.eval()
        loader = self._make_loader(X, Y=None, shuffle=False)
        probs = []

        with torch.no_grad():
            for x_batch in loader:
                x_batch = x_batch.to(self.device, non_blocking=True)
                logits = self.network(x_batch)
                batch_probs = torch.sigmoid(logits).detach().cpu().numpy()
                probs.append(batch_probs.astype(np.float32))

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
        }
        torch.save(checkpoint, output_path)

    def load_checkpoint(self, path: str | Path) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.network.load_state_dict(checkpoint["model_state_dict"])
        self.threshold = float(checkpoint.get("threshold", self.threshold))
        self.history = list(checkpoint.get("history", []))

        scaler_mean = checkpoint.get("scaler_mean")
        scaler_std = checkpoint.get("scaler_std")
        if scaler_mean is not None and scaler_std is not None:
            self.scaler = SequenceStandardizer(
                mean=np.asarray(scaler_mean, dtype=np.float32),
                std=np.asarray(scaler_std, dtype=np.float32),
            )
