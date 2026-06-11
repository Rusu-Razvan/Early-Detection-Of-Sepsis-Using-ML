from __future__ import annotations

from typing import Optional

import numpy as np
import torch

from .AbstractMLModelClass import AbstractMLModel
from DeepLearning.unet1d import UNet1DClassifier


class UNetModel(AbstractMLModel):
    def __init__(
        self,
        in_channels: int,
        mean: np.ndarray,
        std: np.ndarray,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
        base_channels: int = 32,
        depth: int = 3,
        dropout: float = 0.1,
        block_dropout: float = 0.0,
        use_residual: bool = False,
        dilation_growth: int = 1,
    ):
        self.mean = mean.astype(np.float32, copy=False)
        self.std = std.astype(np.float32, copy=False)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = UNet1DClassifier(
            in_channels=in_channels,
            base_channels=base_channels,
            depth=depth,
            dropout=dropout,
            block_dropout=block_dropout,
            use_residual=use_residual,
            dilation_growth=dilation_growth,
        ).to(self.device)

        if checkpoint_path is not None:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state"])

        self.threshold = 0.5

    def train(self, X_train: np.ndarray, Y_train: np.ndarray):
        raise RuntimeError("Use DeepLearning.train_unet to train the U-Net model.")

    def _normalize(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) / self.std).astype(np.float32, copy=False)

    def predict_probabilities(self, X: np.ndarray) -> np.ndarray:
        X_norm = self._normalize(X)
        inputs = torch.from_numpy(X_norm).to(self.device)
        if inputs.ndim != 3:
            raise ValueError(f"Expected X with shape (windows, timesteps, features); got {inputs.shape}")
        inputs = inputs.permute(0, 2, 1).contiguous()

        self.model.eval()
        probs = []
        with torch.no_grad():
            for start in range(0, inputs.shape[0], 512):
                batch = inputs[start:start + 512]
                logits, _ = self.model(batch)
                batch_probs = torch.sigmoid(logits).cpu().numpy()
                probs.append(batch_probs)
        return np.concatenate(probs, axis=0)

    def extract_embeddings(self, X: np.ndarray) -> np.ndarray:
        X_norm = self._normalize(X)
        inputs = torch.from_numpy(X_norm).to(self.device)
        if inputs.ndim != 3:
            raise ValueError(f"Expected X with shape (windows, timesteps, features); got {inputs.shape}")
        inputs = inputs.permute(0, 2, 1).contiguous()

        self.model.eval()
        embeddings = []
        with torch.no_grad():
            for start in range(0, inputs.shape[0], 512):
                batch = inputs[start:start + 512]
                _, batch_emb = self.model(batch, return_embedding=True)
                embeddings.append(batch_emb.cpu().numpy())
        return np.concatenate(embeddings, axis=0)
