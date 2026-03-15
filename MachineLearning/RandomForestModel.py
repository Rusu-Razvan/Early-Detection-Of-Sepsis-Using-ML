from .AbstractMLModelClass import AbstractMLModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import numpy as np

class RandomForestModel(AbstractMLModel):

    def __init__(self, n_estimators = 150, max_depth = 8, class_weight = {0: 1, 1: 40}, random_state = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.class_weight = class_weight
        self.random_state = random_state
        self.model = RandomForestClassifier(n_estimators=self.n_estimators, 
                                            max_depth=self.max_depth, 
                                            class_weight=self.class_weight, 
                                            random_state=self.random_state)
        
    def train(self, X_train: np.ndarray, Y_train: np.ndarray):
        self.model.fit(X_train, Y_train)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_probabilities(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def evaluate(self, X_test: np.ndarray, Y_test: np.ndarray):
        #y_pred = self.predict(X_test)
        probs = self.predict_probabilities(X_test)[:, 1]
        y_pred = (probs > 0.2).astype(int)

        print("Classification Report:")
        print(classification_report(Y_test, y_pred))
        print("Confusion Matrix:")
        print(confusion_matrix(Y_test, y_pred))
        print("ROC AUC Score:")
        print(roc_auc_score(Y_test, self.predict_probabilities(X_test)[:, 1]))