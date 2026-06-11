from __future__ import annotations

import numpy as np

from .AbstractMLModelClass import AbstractMLModel
from .UNetModel import UNetModel


class UNetEmbeddingEnsembleModel(AbstractMLModel):
    def __init__(
        self,
        unet_model: UNetModel,
        tabular_model: AbstractMLModel,
        unet_weight: float = 0.5,
    ):
        if not 0.0 < unet_weight < 1.0:
            raise ValueError("unet_weight must be between 0 and 1")
        self.unet_model = unet_model
        self.tabular_model = tabular_model
        self.unet_weight = float(unet_weight)
        self.threshold = 0.5

    def train(self, X_train: np.ndarray, Y_train: np.ndarray):
        raise RuntimeError("Train U-Net and tabular model separately before ensembling.")

    def predict_probabilities(self, X: np.ndarray) -> np.ndarray:
        unet_probs = self.unet_model.predict_probabilities(X)
        embeddings = self.unet_model.extract_embeddings(X)
        tabular_probs = self.tabular_model.predict_probabilities(embeddings)

        if unet_probs.shape != tabular_probs.shape:
            raise ValueError("Ensemble model predictions must have the same shape.")

        return (self.unet_weight * unet_probs) + ((1.0 - self.unet_weight) * tabular_probs)
