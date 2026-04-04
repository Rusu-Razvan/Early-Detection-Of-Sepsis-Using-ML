from .AbstractMLModelClass import AbstractMLModel
import numpy as np
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, average_precision_score, brier_score_loss, recall_score, precision_recall_curve

class XgBoostModel(AbstractMLModel):
    def __init__(self, random_state=42, n_estimators=100, max_depth=6, learning_rate=0.1, subsample=1.0, colsample_bytree=1.0):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state

        self.model = xgb.XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            random_state=self.random_state,
            use_label_encoder=False,
            eval_metric='logloss',
            verbose = 2
        )

    def train(self, X_train: np.ndarray, Y_train: np.ndarray):
        self.model.fit(X_train, Y_train)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)
    
    def predict_probabilities(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]
    
    def evaluate(self, X_test: np.ndarray, Y_test: np.ndarray):
        threshold = 0.05

        Y_prob = self.predict_probabilities(X_test)

        Y_pred = (Y_prob > threshold).astype(int)

        print("Classification Report:")
        print(classification_report(Y_test, Y_pred))

        print("Confusion Matrix:")
        print(confusion_matrix(Y_test, Y_pred))

        auc_score = roc_auc_score(Y_test, Y_prob)
        print(f"ROC AUC Score: {auc_score:.4f}")

        pr_auc_score = average_precision_score(Y_test, Y_prob)
        print(f"Precision-Recall AUC Score: {pr_auc_score:.4f}")

        brier_loss = brier_score_loss(Y_test, Y_prob)
        print(f"Brier Score Loss: {brier_loss:.4f}")