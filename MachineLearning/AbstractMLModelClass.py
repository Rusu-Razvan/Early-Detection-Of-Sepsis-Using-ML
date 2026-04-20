from abc import ABC, abstractmethod
from typing import Optional
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, classification_report, confusion_matrix, precision_recall_curve, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from skopt import BayesSearchCV
from sklearn.feature_selection import SelectFromModel

class AbstractMLModel(ABC):

    def _positive_class_probs(self, X: np.ndarray) -> np.ndarray:
        proba = np.asarray(self.predict_probabilities(X))

        # Support both wrappers that return full predict_proba matrices and wrappers
        # that return only positive-class probabilities.
        if proba.ndim == 1:
            return proba
        if proba.ndim == 2:
            if proba.shape[1] < 2:
                raise ValueError(
                    f"Expected at least 2 probability columns, got shape {proba.shape}"
                )
            return proba[:, 1]

        raise ValueError(f"Unexpected probability array shape: {proba.shape}")
    
    def build_patient_level_arrays(self, X, Y, group_patient_ids, consecutive_windows):
        if group_patient_ids is None or len(group_patient_ids) == 0:
            raise ValueError("group_patient_ids is empty; cannot build patient-level arrays")

        patient_ids = np.unique(group_patient_ids)
        y_true_patient = []
        y_score_patient = []
        y_pred_patient = []

        probs = self._positive_class_probs(X)

        for patient_id in patient_ids:
            mask = group_patient_ids == patient_id
            if not np.any(mask):
                raise ValueError(f"No windows found for patient_id={patient_id}")

            y_true_patient.append(int(np.any(Y[mask] == 1)))
            patient_probs = probs[mask]
            if patient_probs.size < consecutive_windows:
                patient_score = float(np.max(patient_probs))
            else:
                windows = np.lib.stride_tricks.sliding_window_view(patient_probs, consecutive_windows)
                patient_score = float(np.max(np.min(windows, axis=1)))
            y_score_patient.append(patient_score)
            y_pred_patient.append(self._has_consecutive_windows(patient_probs, self.threshold, consecutive_windows))

        y_true_patient = np.array(y_true_patient, dtype=np.int8)
        y_score_patient = np.array(y_score_patient, dtype=np.float32)
        y_pred_patient = np.array(y_pred_patient, dtype=np.int8)

        return y_true_patient, y_score_patient, y_pred_patient

    def hyperparameter_tuning(self, X_train, Y_train, group_patient_ids_train, param_space, sample_fraction = 0.2, tuning_cv_splits = 3, tuning_n_iter = 15, tuning_n_jobs = 1, random_state = 42):
    
        print("Starting hyperparameter tuning...\n")

        cv = StratifiedGroupKFold(
        n_splits=tuning_cv_splits, 
        shuffle=True, 
        random_state=random_state
        )

        bayes_search = BayesSearchCV(
        self.model,
        search_spaces=param_space,
        n_iter=tuning_n_iter,
        cv=cv,
        scoring='average_precision',
        random_state=random_state,
        n_jobs=tuning_n_jobs,
        refit=True,
        verbose=2,
        )

        if group_patient_ids_train is None or len(group_patient_ids_train) == 0:
            raise ValueError("group_patient_ids_train is empty; cannot do patient-level tuning subsample")

        # Subsample by patient (not by window) so one patient's windows never end up
        # split between sampled and non-sampled sets.
        patient_ids = np.unique(group_patient_ids_train)
        patient_labels = np.array(
            [int(np.any(Y_train[group_patient_ids_train == pid] == 1)) for pid in patient_ids],
            dtype=np.int8,
        )

        sampled_patient_ids, _ = train_test_split(
            patient_ids,
            test_size=1 - sample_fraction,
            stratify=patient_labels,
            random_state=random_state,
        )
        sampled_patient_ids = np.asarray(sampled_patient_ids)
        selected_mask = np.isin(group_patient_ids_train, sampled_patient_ids)

        X_tune = X_train[selected_mask]
        Y_tune = Y_train[selected_mask]
        group_tune = group_patient_ids_train[selected_mask]

        print("Performing Bayesian Optimization...\n")
        bayes_search.fit(X_tune, Y_tune, groups=group_tune)

        best_params = bayes_search.best_params_
        print(f"Best params found: {best_params}\n")

        print("Retraining final model on full X_train...\n")
        #adding the the deafult params from MLModel to final_params, but only those that are not already in best_params
        for param, value in self.model.get_params().items():
            if param not in best_params:
                best_params[param] = value
        final_model = self.model.__class__(**best_params)
        final_model.fit(X_train, Y_train)

        return final_model, best_params, bayes_search.best_score_



    def find_optimal_threshold_window_level(self, final_model, X_val: np.ndarray, Y_val: np.ndarray,target_recall = 0.80) -> float:

        # Threshold calibration pe val set cu modelul final
        if hasattr(final_model, "predict_proba") and hasattr(final_model, "classes_"):
            proba_matrix = final_model.predict_proba(X_val)
            classes = final_model.classes_
        elif hasattr(final_model, "model") and hasattr(final_model.model, "predict_proba") and hasattr(final_model.model, "classes_"):
            proba_matrix = final_model.model.predict_proba(X_val)
            classes = final_model.model.classes_
        else:
            raise TypeError("final_model must be a fitted estimator or a wrapper with .model exposing predict_proba and classes_")

        positive_idx = np.where(classes == 1)[0]
        probs_val = proba_matrix[:, positive_idx[0]]

        precision, recall, thresholds = precision_recall_curve(Y_val, probs_val)

        precision = precision[:-1]
        recall = recall[:-1]

        target_idx = np.where(recall >= target_recall)[0]

        if target_idx.size == 0:
            print(f"No threshold found that achieves the target recall of {target_recall}. Defaulting to  threshold with highest recall.")
            return thresholds[np.argmax(recall)]
        

        optimal_idx = max(target_idx, key = lambda i : (precision[i], recall[i], -thresholds[i]))
        optimal_threshold = thresholds[optimal_idx]

        # Metrici pe val set
        val_auc = roc_auc_score(Y_val, probs_val)
        val_auprc = average_precision_score(Y_val, probs_val)
        val_brier = brier_score_loss(Y_val, probs_val)
        val_recall = recall_score(Y_val, (probs_val >= optimal_threshold).astype(int))

        print(f"Validation AUROC: {val_auc:.4f}")
        print(f"Validation AUPRC: {val_auprc:.4f}")
        print(f"Validation Recall: {val_recall:.4f}")
        print(f"Validation Brier:  {val_brier:.4f}")

        print(f"Optimal threshold found at recall >= {target_recall}: {optimal_threshold} with precision {precision[optimal_idx]} and recall {recall[optimal_idx]}")
        
        return optimal_threshold
    


    def find_optimal_threshold_patient_level(self, X_val, Y_val, group_patient_ids_val, consecutive_windows: int, target_recall=0.8):
            
            y_true_patient, y_score_patient, _ = self.build_patient_level_arrays(X_val, Y_val, group_patient_ids_val, consecutive_windows)

            precision, recall, thresholds = precision_recall_curve(y_true_patient, y_score_patient)

            precision = precision[:-1]
            recall = recall[:-1]

            if thresholds.size == 0:
                raise ValueError("No threshold candidates produced for patient-level calibration")

            target_idx = np.where(recall >= target_recall)[0]

            if target_idx.size == 0:
                print(f"No threshold found that achieves the target recall of {target_recall}. Defaulting to  threshold with highest recall.")
                best_idx = int(np.argmax(recall))
                optimal_threshold = float(thresholds[best_idx])
                self.threshold = optimal_threshold
                achieved_recall = float(recall_score(y_true_patient, (y_score_patient >= self.threshold).astype(int), zero_division=0))
                print(f"Fallback patient-level threshold: {optimal_threshold} | achieved validation recall={achieved_recall:.4f}")
                return optimal_threshold
        

            optimal_idx = max(target_idx, key = lambda i : (precision[i], recall[i], -thresholds[i]))
            optimal_threshold = thresholds[optimal_idx]

            # Keep threshold on the model instance so callers can immediately evaluate
            # even if they ignore this return value.
            self.threshold = optimal_threshold

            # Use >= to match evaluation semantics of triggering on probabilities
            # that are at least the threshold.
            y_pred_at_threshold = (y_score_patient >= self.threshold).astype(int)
            achieved_recall = float(recall_score(y_true_patient, y_pred_at_threshold, zero_division=0))
            achieved_precision = float(np.mean(y_true_patient[y_pred_at_threshold == 1])) if np.any(y_pred_at_threshold == 1) else 0.0

            print(f"Optimal threshold for patient-level evaluation found at recall >= {target_recall}: {optimal_threshold} with precision {precision[optimal_idx]} and recall {recall[optimal_idx]}")
            print(f"Patient-level validation at chosen threshold: precision={achieved_precision:.4f}, recall={achieved_recall:.4f}")
        
            return optimal_threshold
         

    def get_feature_importance(self, feature_names: list) -> dict:
        importances = self.model.feature_importances_
        feature_importance_dict = {feature_names[i]: importances[i] for i in range(len(feature_names))}
        return feature_importance_dict

    
    def feature_selection(self, X: np.ndarray, Y: np.ndarray, threshold: float = 'median', feature_names: list = None) -> np.ndarray:
        selector = SelectFromModel(self.model, prefit=True, threshold=threshold)
        selected_mask = selector.get_support()
        selected_feature_names = np.array(feature_names)[selected_mask]
        removed_feature_names = np.array(feature_names)[~selected_mask]

        return selector, selected_feature_names, removed_feature_names

    
    def write_feature_scores_to_file(self, feature_names: list, filename: str = "feature_importance_scores.txt"):
        importances = self.model.feature_importances_

        ranked_indices = np.argsort(importances)[::-1]

        with open(filename, "w", encoding="utf-8") as score_file:
            score_file.write("rank,feature,importance\n")
            for rank, idx in enumerate(ranked_indices, start=1):
                score_file.write(f"{rank},{feature_names[idx]},{importances[idx]:.10f}\n")

    def write_feature_selection_report_to_file(self, feature_names,selected_feature_names: list, removed_feature_names: list, filename: str = "feature_selection_report.txt"):
        feature_importance_dict = self.get_feature_importance(feature_names)
       
        with open(filename, "w", encoding="utf-8") as report_file:
            report_file.write(f"Selected features: {len(selected_feature_names)} / {len(feature_names)}\n")
            report_file.write(f"Removed features: {len(removed_feature_names)}\n\n")

            report_file.write("Selected feature names:\n")
            for feature_name in selected_feature_names:
                report_file.write(f"{feature_name}: {feature_importance_dict[feature_name]:.10f}\n")

            report_file.write("\nRemoved feature names:\n")
            for feature_name in removed_feature_names:
                report_file.write(f"{feature_name}: {feature_importance_dict[feature_name]:.10f}\n")

    @abstractmethod
    def train(self, X_train: np.ndarray, Y_train: np.ndarray):
        pass

    @abstractmethod
    def predict_probabilities(self, X: np.ndarray) -> np.ndarray:
        pass

    def _has_consecutive_windows(self, probs: np.ndarray, threshold: float, consecutive_windows: int) -> int:
        if consecutive_windows <= 1:
            return int(np.any(probs >= threshold))
        if probs.size < consecutive_windows:
            # Keep behavior consistent with patient_score construction in
            # build_patient_level_arrays for short patient trajectories.
            return int(np.any(probs >= threshold))

        run = 0
        for p in probs:
            if p >= threshold:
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
        
        #EVALUARE WINDOW-LEVEL
        threshold = self.threshold
        probs = self._positive_class_probs(X_test)
        y_pred = (probs >= threshold).astype(int)

        print(f"The threshold is set to {threshold}\n")
        print("Classification Report:")
        print(classification_report(Y_test, y_pred))
        print("Confusion Matrix:")
        print(confusion_matrix(Y_test, y_pred))
        print("ROC AUC Score:")
        print(roc_auc_score(Y_test, probs))
        print("PR AUC Score:")
        print(average_precision_score(Y_test, probs))

        #EVALUARE PATIENT-LEVEL
        if group_patient_ids_test is not None:
            
            patient_ids = np.unique(group_patient_ids_test)

            y_true_patient, y_score_patient, y_pred_patient = self.build_patient_level_arrays(X_test, Y_test, group_patient_ids_test, consecutive_windows)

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
        

    