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
        self.threshold = 0.095

    def train(self, X_train: np.ndarray, Y_train: np.ndarray):
        self.model.fit(X_train, Y_train)

    def predict_probabilities(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)



   