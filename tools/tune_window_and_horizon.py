"""
Grid search for optimal window_size and prediction_horizon parameters.
Uses a 30% subsample of dataset, split 80/20 train/test.
Evaluates only on test set.
"""

import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
import time

from Data.DataLoader import DataLoader
from Data.DataPreprocessing import DataPreprocessor
from MachineLearning.RandomForestModel import RandomForestModel


def tune_window_and_horizon():
    """
    Grid search over window_size and prediction_horizon.
    
    Tests combinations:
    - window_size: 16, 18, 20, 22, 24, 26
    - prediction_horizon: 10, 12, 14, 16, 18, 20
    
    For each combo:
    1. Reprocess data with new parameters (50% subsample)
    2. Train RF on training set (80% of subsample)
    3. Evaluate only on test set (20% of subsample)
    4. Record results
    """
    
    # Hyperparameter grid
    window_sizes = [16, 18, 20, 22, 24, 26]
    prediction_horizons = [10, 12, 14, 16, 18, 20]
    
    # RF hyperparameters (fixed from main.py)
    rf_params = {
        'n_estimators': 200,
        'max_depth': 30,
        'class_weight': 'balanced_subsample',
        'min_samples_split': 5,
        'min_samples_leaf': 20,
        'bootstrap': True,
        'criterion': 'entropy',
        'max_features': 'log2',
        'random_state': 42
    }
    
    # Load raw data
    data_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(data_dir, "Data", "Dataset.csv")
    
    print("Loading raw patient data...\n")
    loader = DataLoader(path)
    all_patients = loader.load_all_patients()
    print(f"Loaded {len(all_patients)} patients.\n")
    
    all_patients = list(all_patients.values())
    # Compute labels per patient for stratification using has_sepsis() method
    patient_labels = np.array([patient.has_sepsis() for patient in all_patients])
    
    # Subsample 30% of patients (stratified)
    subsample_patients, _, subsample_labels, _ = train_test_split(
        all_patients,
        patient_labels,
        train_size=0.3,
        stratify=patient_labels,
        random_state=42
    )
    print(f"Using 30% subsample: {len(subsample_patients)} patients.")
    print(f"  Positive patients: {np.sum(subsample_labels)}/{len(subsample_labels)}\n")
    
    # Split into 80/20 train/test (stratified)
    train_patients, test_patients, train_labels, test_labels = train_test_split(
        subsample_patients,
        subsample_labels,
        train_size=0.8,
        stratify=subsample_labels,
        random_state=42
    )
    
    print(f"Train/Test split (80/20):")
    print(f"  Train: {len(train_patients)} patients, {np.sum(train_labels)} positive")
    print(f"  Test:  {len(test_patients)} patients, {np.sum(test_labels)} positive\n")
    
    # Compute imputation statistics from training data only.
    process_temp = DataPreprocessor()
    global_median = process_temp.compute_global_median(train_patients)
    
    # Store results
    results = []
    
    # Grid search
    total_combos = len(window_sizes) * len(prediction_horizons)
    combo_count = 0
    
    for window_size in window_sizes:
        for prediction_horizon in prediction_horizons:
            combo_count += 1
            print(f"\n{'='*80}")
            print(f"Combo {combo_count}/{total_combos}: window_size={window_size}, prediction_horizon={prediction_horizon}")
            print(f"{'='*80}\n")
            
            start_time = time.time()
            
            try:
                # Create preprocessor with new window parameters
                process = DataPreprocessor(window_size=window_size, prediction_horizon=prediction_horizon)
                
                # Reprocess data (train only, no validation)
                print(f"  Processing training data...")
                X_train, Y_train, group_train = process.create_windows(train_patients, global_median)
                
                print(f"  Processing test data...")
                X_test, Y_test, group_test = process.create_windows(test_patients, global_median)
                
                # Check if we have enough samples
                if X_train.shape[0] < 100 or X_test.shape[0] < 20:
                    print(f"    SKIPPED: Too few samples (train={X_train.shape[0]}, test={X_test.shape[0]})")
                    results.append({
                        'window_size': window_size,
                        'prediction_horizon': prediction_horizon,
                        'status': 'skipped - insufficient samples',
                        'train_samples': X_train.shape[0],
                        'test_samples': X_test.shape[0],
                        'test_patient_auroc': np.nan,
                        'test_patient_prauc': np.nan,
                        'time_sec': time.time() - start_time
                    })
                    continue
                
                print(f"   Data shapes: train={X_train.shape}, test={X_test.shape}")
                
                # Train RF
                print(f"  Training Random Forest...")
                rf = RandomForestModel(**rf_params)
                rf.train(X_train, Y_train)
                
                # Evaluate only on test set (patient-level)
                print(f"  Evaluating on test set...")
                y_true_test, y_score_test, _ = rf.build_patient_level_arrays(
                    X_test, Y_test, group_test, consecutive_windows=3
                )
                
                if len(np.unique(y_true_test)) > 1:
                    test_auroc = roc_auc_score(y_true_test, y_score_test)
                    test_prauc = average_precision_score(y_true_test, y_score_test)
                else:
                    test_auroc = np.nan
                    test_prauc = np.nan
                
                elapsed = time.time() - start_time
                
                print(f"\n    RESULTS:")
                print(f"    Test → AUROC: {test_auroc:.4f}, PR-AUC: {test_prauc:.4f}")
                print(f"    Time: {elapsed:.1f}s")
                
                results.append({
                    'window_size': window_size,
                    'prediction_horizon': prediction_horizon,
                    'status': 'completed',
                    'train_samples': X_train.shape[0],
                    'test_samples': X_test.shape[0],
                    'test_patient_auroc': test_auroc,
                    'test_patient_prauc': test_prauc,
                    'time_sec': elapsed
                })
                
            except Exception as e:
                print(f"   ERROR: {str(e)}")
                results.append({
                    'window_size': window_size,
                    'prediction_horizon': prediction_horizon,
                    'status': f'error - {str(e)[:50]}',
                    'test_patient_auroc': np.nan,
                    'test_patient_prauc': np.nan,
                    'time_sec': time.time() - start_time
                })
    
    # Save results to CSV
    results_df = pd.DataFrame(results)
    results_df.to_csv('window_horizon_tuning_results.csv', index=False)
    
    print(f"\n\n{'='*80}")
    print("GRID SEARCH COMPLETE!")
    print(f"{'='*80}\n")
    
    # Display sorted results
    print("\nTop 10 configurations by Test PR-AUC:\n")
    valid_results = results_df[results_df['status'] == 'completed'].copy()
    if len(valid_results) > 0:
        valid_results_sorted = valid_results.sort_values('test_patient_prauc', ascending=False)
        print(valid_results_sorted[['window_size', 'prediction_horizon', 'test_patient_auroc', 'test_patient_prauc']].head(10).to_string())
        
        print("\n\nTop 10 configurations by Test ROC-AUC:\n")
        valid_results_sorted_auroc = valid_results.sort_values('test_patient_auroc', ascending=False)
        print(valid_results_sorted_auroc[['window_size', 'prediction_horizon', 'test_patient_auroc', 'test_patient_prauc']].head(10).to_string())
    
    print(f"\n\nResults saved to: window_horizon_tuning_results.csv\n")


if __name__ == "__main__":
    tune_window_and_horizon()
