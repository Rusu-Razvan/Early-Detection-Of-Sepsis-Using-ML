from .AbstractMLModelClass import AbstractMLModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, average_precision_score, brier_score_loss, recall_score, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from skopt import BayesSearchCV
from skopt.space import Integer, Categorical
import numpy as np
from typing import Optional, Tuple
from .evaluate_sepsis_score import compute_auc, compute_accuracy_f_measure, compute_prediction_utility

class RandomForestModel(AbstractMLModel):

    def __init__(
        self,
        n_estimators = 500, 
        max_depth = 34,
        class_weight = 'balanced_subsample',
        min_samples_split = 5,
        min_samples_leaf = 22,
        bootstrap = True,
        criterion = 'entropy',
        max_features = 'log2',
        random_state = 42,


        tuning_n_iter: int = 10,
        tuning_cv_splits: int = 3,
        tuning_n_jobs: int = 1
    ):
        
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.class_weight = class_weight
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.bootstrap = bootstrap
        self.criterion = criterion
        self.max_features = max_features

        self.tuning_n_iter = tuning_n_iter
        self.tuning_cv_splits = tuning_cv_splits
        self.tuning_n_jobs = tuning_n_jobs

        self.model = RandomForestClassifier(n_estimators=self.n_estimators, 
                                            max_depth=self.max_depth, 
                                            class_weight=self.class_weight, 
                                            min_samples_split=self.min_samples_split,
                                            min_samples_leaf=self.min_samples_leaf,
                                            random_state=self.random_state,
                                            bootstrap=self.bootstrap,
                                            criterion=self.criterion,
                                            max_features=self.max_features,
                                            verbose = 1,
                                            n_jobs=-1) #only used when not tuning 
        
        self.target_recall = 0.80
        self.threshold = 0.045

    #2 consecutive window alert + per patient evaluation

    def train(self, X_train: np.ndarray, Y_train: np.ndarray):
        self.model.fit(X_train, Y_train)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_probabilities(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def _has_consecutive_windows(self, probs: np.ndarray, threshold: float, consecutive_windows: int) -> int:
        if consecutive_windows <= 1:
            return int(np.any(probs > threshold))

        run = 0
        for p in probs:
            if p > threshold:
                run += 1
                if run >= consecutive_windows:
                    return 1
            else:
                run = 0
        return 0

    def evaluate(
        self,
        X_test: np.ndarray,
        Y_test: np.ndarray,
        group_patient_ids_test: Optional[np.ndarray] = None,
        consecutive_windows: int = 1,
    ):
        
        threshold = self.threshold
        probs = self.predict_probabilities(X_test)[:, 1]
        y_pred = (probs > threshold).astype(int)

        print(f"The threshold is set to {threshold}\n")
        print("Classification Report:")
        print(classification_report(Y_test, y_pred))
        print("Confusion Matrix:")
        print(confusion_matrix(Y_test, y_pred))
        print("ROC AUC Score:")
        print(roc_auc_score(Y_test, probs))
        print("PR AUC Score:")
        print(average_precision_score(Y_test, probs))

        if group_patient_ids_test is not None:
            patient_ids = np.unique(group_patient_ids_test)
            y_true_patient = []
            y_score_patient = []
            y_pred_patient = []

            for patient_id in patient_ids:
                mask = group_patient_ids_test == patient_id
                y_true_patient.append(int(np.any(Y_test[mask] == 1)))
                patient_probs = probs[mask]
                patient_score = float(np.max(patient_probs))
                y_score_patient.append(patient_score)
                y_pred_patient.append(self._has_consecutive_windows(patient_probs, threshold, consecutive_windows))

            y_true_patient = np.array(y_true_patient, dtype=np.int8)
            y_score_patient = np.array(y_score_patient, dtype=np.float32)
            y_pred_patient = np.array(y_pred_patient, dtype=np.int8)

            print("\nPatient-level evaluation:")
            print(f"Patients evaluated: {len(patient_ids)}")
            print(f"Patient alert rule: {consecutive_windows} consecutive windows")
            print("Patient-level Classification Report:")
            print(classification_report(y_true_patient, y_pred_patient))
            print("Patient-level Confusion Matrix:")
            print(confusion_matrix(y_true_patient, y_pred_patient))

            if np.unique(y_true_patient).size < 2:
                print("Patient-level ROC AUC Score: n/a (single class)")
            else:
                print("Patient-level ROC AUC Score:")
                print(roc_auc_score(y_true_patient, y_score_patient))

            print("Patient-level PR AUC Score:")
            print(average_precision_score(y_true_patient, y_score_patient))
