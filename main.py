from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from Data.DataLoader import DataLoader
from Data.DataPreprocessing import DataPreprocessor
from MachineLearning.RandomForestModel import RandomForestModel
from MachineLearning.XGBoostModel import XgBoostModel
import os
import numpy as np
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.feature_selection import SelectFromModel 
from typing import Tuple

precomputed_files = [
        "X_train.npy",
        "Y_train.npy",
        "X_val.npy",
        "Y_val.npy",
        "X_test.npy",
        "Y_test.npy",
        "group_patient_ids_train.npy",
        "group_patient_ids_val.npy",
        "group_patient_ids_test.npy"
    ]

precomputed_files_xgb_native_missing = [
        "X_train_xgb_native_missing.npy",
        "Y_train_xgb_native_missing.npy",
        "X_val_xgb_native_missing.npy",
        "Y_val_xgb_native_missing.npy",
        "X_test_xgb_native_missing.npy",
        "Y_test_xgb_native_missing.npy",
        "group_patient_ids_train_xgb_native_missing.npy",
        "group_patient_ids_val_xgb_native_missing.npy",
        "group_patient_ids_test_xgb_native_missing.npy"
    ]

def create_and_load_model_data( data_dir, process = DataPreprocessor()) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    
    path = os.path.join(data_dir, "Data", "Dataset.csv")

    print(f"Path: {path}\n",)

    loader = DataLoader(path)

    def log_patient_coverage(split_name: str, input_patients, group_ids: np.ndarray) -> None:
        patients_with_windows = len(np.unique(group_ids))
        excluded_patients = len(input_patients) - patients_with_windows
        print(
            f"{split_name} patient coverage: "
            f"input={len(input_patients)}, with_windows={patients_with_windows}, excluded={excluded_patients}"
        )
   
    if all(os.path.exists(path) for path in precomputed_files):
        print("Loading precomputed data\n")
        X_train = np.load("X_train.npy").astype(np.float32, copy=False)
        Y_train = np.load("Y_train.npy")
        X_val = np.load("X_val.npy").astype(np.float32, copy=False)
        Y_val = np.load("Y_val.npy")
        X_test = np.load("X_test.npy").astype(np.float32, copy=False)
        Y_test = np.load("Y_test.npy")
        group_patient_ids_train = np.load("group_patient_ids_train.npy")
        group_patient_ids_val = np.load("group_patient_ids_val.npy")
        group_patient_ids_test = np.load("group_patient_ids_test.npy")

        print("Loaded precomputed data\n")

    else:
        print("Computing data\n")

        patients = loader.load_all_patients()
    
        print(f"Loaded {len(patients)} patients.\n")

        train_patients, val_patients, test_patients = process.split_patients_train_val_test(
            patients,
            train_size=0.70,
            val_size=0.15,
            test_size=0.15,
            random_state=42,
        )

        print("Split the patients into train/val/test (70/15/15)\n")

        global_means = process.compute_global_means(train_patients)

        print("Computed global means\n")
        print(f"Global means:\n{global_means}\n")

        X_train, Y_train, group_patient_ids_train = process.create_windows(train_patients, global_means)
        log_patient_coverage("Train", train_patients, group_patient_ids_train)

        np.save("X_train.npy", X_train)
        np.save("Y_train.npy", Y_train)
        np.save("group_patient_ids_train.npy", group_patient_ids_train)

        print("Created windows, X_train, Y_train with train patients")

        X_val, Y_val, group_patient_ids_val = process.create_windows(val_patients, global_means)
        log_patient_coverage("Validation", val_patients, group_patient_ids_val)

        np.save("X_val.npy", X_val)
        np.save("Y_val.npy", Y_val)
        np.save("group_patient_ids_val.npy", group_patient_ids_val)

        print("Created windows, X_val, Y_val with validation patients")

        X_test, Y_test, group_patient_ids_test = process.create_windows(test_patients, global_means)
        log_patient_coverage("Test", test_patients, group_patient_ids_test)

        np.save("X_test.npy", X_test)
        np.save("Y_test.npy", Y_test)
        np.save("group_patient_ids_test.npy", group_patient_ids_test)

        print("Created windows, X_test, Y_test with test patients")

    return X_train, Y_train, X_val, Y_val, X_test, Y_test, group_patient_ids_train, group_patient_ids_val, group_patient_ids_test

def create_and_load_xgb_native_missing_data(data_dir, process = DataPreprocessor()) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    path = os.path.join(data_dir, "Data", "Dataset.csv")
    print(f"Path for XGBoost native-missing data: {path}\n")
    loader = DataLoader(path)

    def log_patient_coverage(split_name: str, input_patients, group_ids: np.ndarray) -> None:
        patients_with_windows = len(np.unique(group_ids))
        excluded_patients = len(input_patients) - patients_with_windows
        print(
            f"{split_name} patient coverage: "
            f"input={len(input_patients)}, with_windows={patients_with_windows}, excluded={excluded_patients}"
        )

    if all(os.path.exists(path) for path in precomputed_files_xgb_native_missing):
        print("Loading precomputed XGBoost native-missing data\n")
        X_train = np.load("X_train_xgb_native_missing.npy").astype(np.float32, copy=False)
        Y_train = np.load("Y_train_xgb_native_missing.npy")
        X_val = np.load("X_val_xgb_native_missing.npy").astype(np.float32, copy=False)
        Y_val = np.load("Y_val_xgb_native_missing.npy")
        X_test = np.load("X_test_xgb_native_missing.npy").astype(np.float32, copy=False)
        Y_test = np.load("Y_test_xgb_native_missing.npy")
        group_patient_ids_train = np.load("group_patient_ids_train_xgb_native_missing.npy")
        group_patient_ids_val = np.load("group_patient_ids_val_xgb_native_missing.npy")
        group_patient_ids_test = np.load("group_patient_ids_test_xgb_native_missing.npy")
        print("Loaded precomputed XGBoost native-missing data\n")
    else:
        print("Computing XGBoost native-missing data\n")
        patients = loader.load_all_patients()
        print(f"Loaded {len(patients)} patients.\n")
        train_patients, val_patients, test_patients = process.split_patients_train_val_test(
            patients, train_size=0.70, val_size=0.15, test_size=0.15, random_state=42
        )
        print("Split the patients into train/val/test (70/15/15)\n")

        X_train, Y_train, group_patient_ids_train = process.create_windows(
            train_patients, global_means=None, use_imputation=False
        )
        log_patient_coverage("Train (xgb native missing)", train_patients, group_patient_ids_train)
        np.save("X_train_xgb_native_missing.npy", X_train)
        np.save("Y_train_xgb_native_missing.npy", Y_train)
        np.save("group_patient_ids_train_xgb_native_missing.npy", group_patient_ids_train)

        X_val, Y_val, group_patient_ids_val = process.create_windows(
            val_patients, global_means=None, use_imputation=False
        )
        log_patient_coverage("Validation (xgb native missing)", val_patients, group_patient_ids_val)
        np.save("X_val_xgb_native_missing.npy", X_val)
        np.save("Y_val_xgb_native_missing.npy", Y_val)
        np.save("group_patient_ids_val_xgb_native_missing.npy", group_patient_ids_val)

        X_test, Y_test, group_patient_ids_test = process.create_windows(
            test_patients, global_means=None, use_imputation=False
        )
        log_patient_coverage("Test (xgb native missing)", test_patients, group_patient_ids_test)
        np.save("X_test_xgb_native_missing.npy", X_test)
        np.save("Y_test_xgb_native_missing.npy", Y_test)
        np.save("group_patient_ids_test_xgb_native_missing.npy", group_patient_ids_test)
        print("Created XGBoost native-missing train/val/test windows\n")

    return X_train, Y_train, X_val, Y_val, X_test, Y_test, group_patient_ids_train, group_patient_ids_val, group_patient_ids_test

def run_xgb_pipeline(
    label: str,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    group_patient_ids_train: np.ndarray,
    group_patient_ids_val: np.ndarray,
    group_patient_ids_test: np.ndarray,
):
    print(f"\n{'=' * 90}")
    print(f"XGBoost experiment: {label}")
    print(f"{'=' * 90}\n")

    positive_count = int(np.count_nonzero(Y_train))
    negative_count = int(len(Y_train) - positive_count)
    if positive_count == 0:
        raise ValueError(f"Y_train has no positive labels for '{label}'; cannot compute scale_pos_weight")
    scale_pos_weight = negative_count / positive_count

    xgb = XgBoostModel(
        n_estimators=250,
        max_depth=8,
        learning_rate=0.1,
        min_child_weight=2.0,
        subsample=0.8,
        scale_pos_weight=scale_pos_weight
    )

    xgb_param_space = {
        "n_estimators": (100, 500),
        "max_depth": (3, 10),
        "learning_rate": (0.01, 0.3),
        "subsample": (0.5, 1.0),
        "min_child_weight": (1, 10),
    }

    best_xgb, best_params, best_pr_auc_score = xgb.hyperparameter_tuning(
        X_train, Y_train, group_patient_ids_train, xgb_param_space
    )
    xgb.model = best_xgb
    print(f"Best hyperparameters for XGBoost ({label}):\n{best_params}\n")
    print(f"Best PR AUC Score from tuning XGBoost ({label}): {best_pr_auc_score}\n")

    xgb.threshold = xgb.find_optimal_threshold_patient_level(
        X_val, Y_val, group_patient_ids_val, consecutive_windows=3, target_recall=0.80
    )
    print(f"XGBoost evaluation with 3 consecutive windows alert rule ({label}):\n")
    xgb.evaluate(X_test, Y_test, group_patient_ids_test, consecutive_windows=3)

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


'''
#SCORE FROM THE CURRENT VERSION 

'''