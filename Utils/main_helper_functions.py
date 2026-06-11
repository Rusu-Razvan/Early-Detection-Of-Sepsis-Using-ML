from Data.DataLoader import DataLoader
from Data.DataPreprocessing import DataPreprocessor
from MachineLearning.RandomForestModel import RandomForestModel
from MachineLearning.XGBoostModel import XgBoostModel
import os
import numpy as np
from typing import Optional, Tuple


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

precomputed_seq_files = [
        "X_seq_train.npy",
        "Y_seq_train.npy",
        "X_seq_val.npy",
        "Y_seq_val.npy",
        "X_seq_test.npy",
        "Y_seq_test.npy",
        "group_patient_ids_seq_train.npy",
        "group_patient_ids_seq_val.npy",
        "group_patient_ids_seq_test.npy",
        "X_seq_scaler.npz",
    ]

def log_patient_coverage(split_name: str, input_patients, group_ids: np.ndarray) -> None:
        patients_with_windows = len(np.unique(group_ids))
        excluded_patients = len(input_patients) - patients_with_windows
        print(
            f"{split_name} patient coverage: "
            f"input={len(input_patients)}, with_windows={patients_with_windows}, excluded={excluded_patients}"
        )

def create_and_load_model_data( data_dir, process = DataPreprocessor()) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    
    path = os.path.join(data_dir, "Data", "Dataset.csv")

    print(f"Path: {path}\n",)

    loader = DataLoader(path)

   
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

        global_means = process.compute_global_median(train_patients)

        print("Computed global median\n")
        print(f"Global median:\n{global_means}\n")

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

def fit_sequence_standardizer(X_seq_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if X_seq_train.ndim != 3:
        raise ValueError(f"X_seq_train must be 3D (windows, timesteps, features); got shape {X_seq_train.shape}")
    mean = X_seq_train.mean(axis=(0, 1), dtype=np.float64)
    std = X_seq_train.std(axis=(0, 1), dtype=np.float64)
    std = np.where(std < 1e-8, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)

def apply_sequence_standardizer(
    X_seq: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    if X_seq.ndim != 3:
        raise ValueError(f"X_seq must be 3D (windows, timesteps, features); got shape {X_seq.shape}")
    return ((X_seq - mean) / std).astype(np.float32, copy=False)

def create_and_load_sequence_data(
    data_dir,
    process = DataPreprocessor(),
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, Tuple[np.ndarray, np.ndarray]
]:
    path = os.path.join(data_dir, "Data", "Dataset.csv")

    if all(os.path.exists(path) for path in precomputed_seq_files):
        print("Loading precomputed sequence data\n")
        X_seq_train = np.load("X_seq_train.npy").astype(np.float32, copy=False)
        Y_seq_train = np.load("Y_seq_train.npy")
        X_seq_val = np.load("X_seq_val.npy").astype(np.float32, copy=False)
        Y_seq_val = np.load("Y_seq_val.npy")
        X_seq_test = np.load("X_seq_test.npy").astype(np.float32, copy=False)
        Y_seq_test = np.load("Y_seq_test.npy")
        group_patient_ids_seq_train = np.load("group_patient_ids_seq_train.npy")
        group_patient_ids_seq_val = np.load("group_patient_ids_seq_val.npy")
        group_patient_ids_seq_test = np.load("group_patient_ids_seq_test.npy")

        scaler_path = "X_seq_scaler.npz"
        if os.path.exists(scaler_path):
            scaler_data = np.load(scaler_path)
            mean = scaler_data["mean"].astype(np.float32, copy=False)
            std = scaler_data["std"].astype(np.float32, copy=False)
        else:
            mean, std = fit_sequence_standardizer(X_seq_train)
            np.savez(scaler_path, mean=mean, std=std)

        print("Loaded precomputed sequence data\n")
    else:
        print("Computing sequence data\n")

        loader = DataLoader(path)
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

        global_median = process.compute_global_median(train_patients)
        print("Computed global median\n")

        X_seq_train, Y_seq_train, group_patient_ids_seq_train = process.create_sequence_windows(
            train_patients,
            global_median,
        )
        np.save("X_seq_train.npy", X_seq_train)
        np.save("Y_seq_train.npy", Y_seq_train)
        np.save("group_patient_ids_seq_train.npy", group_patient_ids_seq_train)

        X_seq_val, Y_seq_val, group_patient_ids_seq_val = process.create_sequence_windows(
            val_patients,
            global_median,
        )
        np.save("X_seq_val.npy", X_seq_val)
        np.save("Y_seq_val.npy", Y_seq_val)
        np.save("group_patient_ids_seq_val.npy", group_patient_ids_seq_val)

        X_seq_test, Y_seq_test, group_patient_ids_seq_test = process.create_sequence_windows(
            test_patients,
            global_median,
        )
        np.save("X_seq_test.npy", X_seq_test)
        np.save("Y_seq_test.npy", Y_seq_test)
        np.save("group_patient_ids_seq_test.npy", group_patient_ids_seq_test)

        mean, std = fit_sequence_standardizer(X_seq_train)
        np.savez("X_seq_scaler.npz", mean=mean, std=std)

    return (
        X_seq_train, Y_seq_train,
        X_seq_val, Y_seq_val,
        X_seq_test, Y_seq_test,
        group_patient_ids_seq_train,
        group_patient_ids_seq_val,
        group_patient_ids_seq_test,
        (mean, std),
    )

def run_ml_pipeline(
    ml_model,
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    group_patient_ids_train: np.ndarray,
    group_patient_ids_val: np.ndarray,
    group_patient_ids_test: np.ndarray,
    train_model: bool = True,
    evaluate_model: bool = True,
    find_optimal_threshold_patient_level: bool = True,
    find_optimnal_threshold_window_level: bool = False,
    hyperparameter_tuning: bool = False,
    hyperparameter_tuning_param_space: dict = None,
    consecutive_windows_for_evaluation: int = 3,
    evaluate_kwargs: Optional[dict] = None,
):
    

    if find_optimal_threshold_patient_level == find_optimnal_threshold_window_level == True:
        raise ValueError("Exactly one of find_optimal_threshold_patient_level or find_optimnal_threshold_window_level must be True")

    if hyperparameter_tuning is True and train_model is True:
        raise ValueError("Hyperparameter tuning already trains the model afterwards, so they cannot both be True")

    if hyperparameter_tuning is True and hyperparameter_tuning_param_space is None:
        raise ValueError("hyperparameter_tuning_param_space must be provided if hyperparameter_tuning is True")

    if isinstance(ml_model, RandomForestModel):
        ml_model_name = "Random Forest"
    elif isinstance(ml_model, XgBoostModel):
        ml_model_name = "XGBoost"
    else:
        ml_model_name = "ML Model"
    print(f"\n{'=' * 90}")
    print(f" Running {ml_model_name} pipeline")
    print(f"{'=' * 90}\n")

    

    if hyperparameter_tuning is True:
        print(f"Starting hyperparameter tuning for {ml_model_name}...\n")
        best_xgb, best_params, best_pr_auc_score = ml_model.hyperparameter_tuning(
            X_train,
            Y_train,
            group_patient_ids_train,
            hyperparameter_tuning_param_space,
            sample_fraction=0.5,
            tuning_cv_splits=3,
            tuning_n_iter=15,
            consecutive_windows=consecutive_windows_for_evaluation,
            scoring_metric="average_precision",
            early_stopping_rounds=50,
        )
        ml_model.model = best_xgb
        print(f"Best hyperparameters for {ml_model_name}:\n{best_params}\n")
        print(f"Best PR AUC Score from tuning {ml_model_name}:\n{best_pr_auc_score}\n")
    
    if train_model is True:
        print(f"Training {ml_model_name}...\n")
        ml_model.train(X_train, Y_train)


    if find_optimal_threshold_patient_level is True:
        print(f"Finding optimal patient-level threshold for {ml_model_name} with target recall \n")
        ml_model.threshold = ml_model.find_optimal_threshold_patient_level(
            X_val, Y_val, group_patient_ids_val, consecutive_windows=consecutive_windows_for_evaluation, target_recall=0.80
        )

    if find_optimnal_threshold_window_level is True:
        print(f"Finding optimal window-level threshold for {ml_model_name} with target recall \n")
        ml_model.threshold = ml_model.find_optimal_threshold_window_level(
            X_val, Y_val, target_recall=0.80
        )

    if evaluate_model is True:
        evaluate_kwargs = dict(evaluate_kwargs or {})
        evaluate_kwargs.setdefault("model_display_name", ml_model_name)

        if "reliability_plot_prefix" not in evaluate_kwargs:
            evaluate_kwargs["reliability_plot_prefix"] = "calibrated_eval"

        print(f"{ml_model_name} evaluation with {consecutive_windows_for_evaluation} consecutive windows alert rule:\n")
        ml_model.evaluate(
            X_test,
            Y_test,
            group_patient_ids_test,
            consecutive_windows=consecutive_windows_for_evaluation,
            **evaluate_kwargs,
        )
