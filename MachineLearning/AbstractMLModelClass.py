from abc import ABC, abstractmethod
import numpy as np

class AbstractMLModel(ABC):
    @abstractmethod
    def train(self, X_train: np.ndarray, Y_train: np.ndarray):
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        pass

    @abstractmethod
    def predict_probabilities(self, X: np.ndarray) -> np.ndarray:
        pass

    @abstractmethod
    def evaluate(self, X_test: np.ndarray, Y_test: np.ndarray):
        pass

    