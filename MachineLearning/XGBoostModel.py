from .AbstractMLModelClass import AbstractMLModel
import numpy as np
import xgboost as xgb
from typing import Any, Optional

class XgBoostModel(AbstractMLModel):
    #Changed the default parameters to the ones found with Bayesian optimization with Optuna
    def __init__(
        self,
        random_state=42,
        n_estimators=487,
        max_depth=3,
        learning_rate=0.026,
        min_child_weight=7,
        subsample=0.77,
        colsample_bytree=0.67,
        scale_pos_weight=1.0,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.scale_pos_weight = scale_pos_weight
        self.random_state = random_state

        self.model = xgb.XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            min_child_weight=self.min_child_weight,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            scale_pos_weight=self.scale_pos_weight,
            # Hardcoded stable defaults; keep constructor focused on the highest-impact knobs.
            objective="binary:logistic",
            eval_metric='logloss',
            tree_method="hist",
            reg_lambda=0.505,
            reg_alpha=2.68,
            gamma=1.06,
            n_jobs=-1,
            random_state=self.random_state,
        )
        self.threshold = 0.05

    def train(self, X_train: np.ndarray, Y_train: np.ndarray):
        self.model.fit(X_train, Y_train)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)
    
    def predict_probabilities(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)
    
    def evaluate(
        self,
        X_test: np.ndarray,
        Y_test: np.ndarray,
        group_patient_ids_test: Optional[np.ndarray] = None,
        consecutive_windows: int = 1,
        **kwargs: Any,
    ):
        return super().evaluate(
            X_test,
            Y_test,
            group_patient_ids_test,
            consecutive_windows,
            **kwargs,
        )