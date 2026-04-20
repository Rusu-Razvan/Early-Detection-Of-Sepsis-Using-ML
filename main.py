from Data.DataLoader import DataLoader
from Data.DataPreprocessing import DataPreprocessor
from MachineLearning.RandomForestModel import RandomForestModel
from MachineLearning.XGBoostModel import XgBoostModel
from Utils.loading_data_main_helper import create_and_load_model_data, log_patient_coverage, create_and_load_xgb_native_missing_data, run_xgb_pipeline
import os
import numpy as np
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.feature_selection import SelectFromModel 
from typing import Tuple



def main():

    rf = RandomForestModel(n_estimators = 500, 
        max_depth = 34,
        class_weight = 'balanced_subsample',
        min_samples_split = 5, #5
        min_samples_leaf = 22, #22
        bootstrap = True,
        criterion = 'entropy',
        max_features = 'log2',
        random_state = 42
        )

    process = DataPreprocessor()

    data_dir = os.path.dirname(os.path.abspath(__file__))

    X_train, Y_train, X_val, Y_val, X_test, Y_test, group_patient_ids_train, group_patient_ids_val, group_patient_ids_test = create_and_load_model_data(data_dir, process)
    X_train_xgb_native_missing, Y_train_xgb_native_missing, X_val_xgb_native_missing, Y_val_xgb_native_missing, X_test_xgb_native_missing, Y_test_xgb_native_missing, group_patient_ids_train_xgb_native_missing, group_patient_ids_val_xgb_native_missing, group_patient_ids_test_xgb_native_missing = create_and_load_xgb_native_missing_data(data_dir, process)

    rf.train(X_train, Y_train)
    rf.threshold = rf.find_optimal_threshold_patient_level(X_val, Y_val, group_patient_ids_val, consecutive_windows=3, target_recall=0.80)
    print("\n" + "=" * 90)
    print("RandomForest baseline (imputed data)")
    print("=" * 90 + "\n")
    print("Evaluation with 3 consecutive windows alert rule:\n")
    rf.evaluate(X_test,Y_test,group_patient_ids_test,consecutive_windows=3)

    run_xgb_pipeline(
        "imputed precomputed train/val/test",
        X_train, Y_train, X_val, Y_val, X_test, Y_test,
        group_patient_ids_train, group_patient_ids_val, group_patient_ids_test,
    )

    run_xgb_pipeline(
        "native missing values (no imputation)",
        X_train_xgb_native_missing,
        Y_train_xgb_native_missing,
        X_val_xgb_native_missing,
        Y_val_xgb_native_missing,
        X_test_xgb_native_missing,
        Y_test_xgb_native_missing,
        group_patient_ids_train_xgb_native_missing,
        group_patient_ids_val_xgb_native_missing,
        group_patient_ids_test_xgb_native_missing,
    )


if __name__ == "__main__":
    main()


