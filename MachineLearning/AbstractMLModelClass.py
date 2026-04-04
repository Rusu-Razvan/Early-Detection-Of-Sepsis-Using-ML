from abc import ABC, abstractmethod
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from skopt import BayesSearchCV

class AbstractMLModel(ABC):
    def hyperparameter_tuning(self, MLModel, X_train, Y_train, group_patient_ids_train, param_space, sample_fraction = 0.2, tuning_cv_splits = 3, tuning_n_iter = 15, tuning_n_jobs = 1, random_state = 42):
    
        print("Starting hyperparameter tuning...\n")

        cv = StratifiedGroupKFold(
        n_splits=tuning_cv_splits, 
        shuffle=True, 
        random_state=random_state
        )

        bayes_search = BayesSearchCV(
        MLModel,
        search_spaces=param_space,
        n_iter=tuning_n_iter,
        cv=cv,
        scoring='average_precision',
        random_state=random_state,
        n_jobs=tuning_n_jobs,
        refit=True,
        verbose=2,
        )

        X_tune, _ , Y_tune, _ , group_tune, _ = train_test_split(
            X_train,
            Y_train,
            group_patient_ids_train,
            test_size = 1 - sample_fraction,
            stratify = Y_train,
            random_state = random_state
        )

        print("Performing Bayesian Optimization...\n")
        bayes_search.fit(X_tune, Y_tune, groups=group_tune)

        best_params = bayes_search.best_params_
        print(f"Best params found: {best_params}\n")

        print("Retraining final model on full X_train...\n")
        #adding the the deafult params from MLModel to final_params, but only those that are not already in best_params
        for param, value in MLModel().get_params().items():
            if param not in best_params:
                best_params[param] = value
        final_model = MLModel(**best_params)
        final_model.fit(X_train, Y_train)

        return final_model, best_params, bayes_search.best_score_




    def find_optimal_threshold(self, final_model, X_val: np.ndarray, Y_val: np.ndarray,target_recall = 0.80) -> float:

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
        val_recall = recall_score(Y_val, (probs_val > optimal_threshold).astype(int))

        print(f"Validation AUROC: {val_auc:.4f}")
        print(f"Validation AUPRC: {val_auprc:.4f}")
        print(f"Validation Recall: {val_recall:.4f}")
        print(f"Validation Brier:  {val_brier:.4f}")

        print(f"Optimal threshold found at recall >= {target_recall}: {optimal_threshold} with precision {precision[optimal_idx]} and recall {recall[optimal_idx]}")
        
        return optimal_threshold
    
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

    