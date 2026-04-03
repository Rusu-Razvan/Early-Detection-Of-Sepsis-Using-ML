from .AbstractMLModelClass import AbstractMLModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, average_precision_score, brier_score_loss, recall_score, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from skopt import BayesSearchCV
from skopt.space import Integer, Categorical
import numpy as np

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
                                            verbose = 1)
                                            #n_jobs=-1) #only used when not tuning 
        
        self.target_recall = 0.80
        self.threshold = 0.045
        
    

    def find_optimal_threshold(self, Y_val: np.ndarray, probs_val: np.ndarray) -> float:
        precision, recall, thresholds = precision_recall_curve(Y_val, probs_val)

        precision = precision[:-1]
        recall = recall[:-1]

        target_idx = np.where(recall >= self.target_recall)[0]

        if target_idx.size == 0:
            print(f"No threshold found that achieves the target recall of {self.target_recall}. Defaulting to  threshold with highest recall.")
            return thresholds[np.argmax(recall)]
        

        optimal_idx = max(target_idx, key = lambda i : (precision[i], recall[i], -thresholds[i]))
        optimal_threshold = thresholds[optimal_idx]

        print(f"Optimal threshold found at recall >= {self.target_recall}: {optimal_threshold} with precision {precision[optimal_idx]} and recall {recall[optimal_idx]}")
        return optimal_threshold


    

    def get_tuning_data(self, X_train: np.ndarray, Y_train: np.ndarray, group_patient_ids_train: np.ndarray, sample_fraction: float = 0.2, random_state: int = 42):
        
        X_tune, _ , Y_tune, _ , group_tune, _ = train_test_split(
            X_train,
            Y_train,
            group_patient_ids_train,
            test_size = 1 - sample_fraction,
            stratify = Y_train,
            random_state = random_state
        )

        return X_tune, Y_tune, group_tune



    def hyperparameter_tuning(self, X_train, Y_train, group_patient_ids_train, X_val, Y_val):
    
        if np.unique(Y_val).size < 2:
            raise ValueError("Validation set must contain both classes.")

        print("Starting hyperparameter tuning for Random Forest...\n")

        param_space = {
        'n_estimators': Integer(300, 500),
        'max_depth': Integer(25, 40),
        'min_samples_leaf': Integer(10, 25),
        'min_samples_split': Integer(2, 10),
        }

        cv = StratifiedGroupKFold(
        n_splits=self.tuning_cv_splits, 
        shuffle=True, 
        random_state=self.random_state
        )

        rf = RandomForestClassifier(
        random_state=self.random_state,
        n_jobs=-1,
        class_weight='balanced_subsample',
        criterion='entropy',
        bootstrap=True,
        )

        bayes_search = BayesSearchCV(
        rf,
        search_spaces=param_space,
        n_iter=self.tuning_n_iter,
        cv=cv,
        scoring='average_precision',
        random_state=self.random_state,
        n_jobs=self.tuning_n_jobs,
        refit=True,
        verbose=2,
        )

        X_tune, Y_tune, group_tune = self.get_tuning_data(
        X_train, Y_train, group_patient_ids_train
        )

        print("Performing Bayesian Optimization...\n")
        bayes_search.fit(X_tune, Y_tune, groups=group_tune)

        best_params = bayes_search.best_params_
        print(f"Best params found: {best_params}\n")

        final_params = dict(best_params)
        #final_params["n_estimators"] = 550


        print("Retraining final model on full X_train...\n")
        final_model = RandomForestClassifier(
        **final_params,
        max_features = 'log2',
        class_weight='balanced_subsample',
        criterion='entropy',
        bootstrap=True,
        random_state=self.random_state,
        n_jobs=-1,
        verbose=1
        )
        final_model.fit(X_train, Y_train)
        self.model = final_model

        # Threshold calibration pe val set cu modelul final
        proba_matrix = final_model.predict_proba(X_val)
        positive_idx = np.where(final_model.classes_ == 1)[0]
        probs_val = proba_matrix[:, positive_idx[0]]

        self.threshold = float(self.find_optimal_threshold(Y_val, probs_val))

        # Metrici pe val set
        val_auc = roc_auc_score(Y_val, probs_val)
        val_auprc = average_precision_score(Y_val, probs_val)
        val_brier = brier_score_loss(Y_val, probs_val)
        val_recall = recall_score(Y_val, (probs_val > self.threshold).astype(int))

        print(f"Validation AUROC: {val_auc:.4f}")
        print(f"Validation AUPRC: {val_auprc:.4f}")
        print(f"Validation Recall: {val_recall:.4f}")
        print(f"Validation Brier:  {val_brier:.4f}")

        return final_model, best_params, bayes_search.best_score_, self.threshold

    def train(self, X_train: np.ndarray, Y_train: np.ndarray):
        self.model.fit(X_train, Y_train)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_probabilities(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def evaluate(self, X_test: np.ndarray, Y_test: np.ndarray):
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
