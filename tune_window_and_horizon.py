"""
Grid search for optimal window_size and prediction_horizon parameters.
Uses 50% subsample of dataset, split 80/20 train/test.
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
    
    # Compute global means from training data
    process_temp = DataPreprocessor()
    global_means = process_temp.compute_global_means(train_patients)
    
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
                X_train, Y_train, group_train = process.create_windows(train_patients, global_means)
                
                print(f"  Processing test data...")
                X_test, Y_test, group_test = process.create_windows(test_patients, global_means)
                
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

'''window_size,prediction_horizon,status,train_samples,test_samples,test_patient_auroc,test_patient_prauc,time_sec
16,10,completed,226580,56750,0.8175956199076236,0.2961014722295181,131.37712836265564
16,12,completed,226580,56750,0.8219333298735447,0.3183082091688688,131.6823604106903
16,14,completed,226580,56750,0.8249952427906655,0.3404484054646655,142.5353741645813
16,16,completed,226580,56750,0.8288529070873769,0.3296509323144675,145.3222577571869
16,18,completed,226580,56750,0.8166960748698254,0.3349503345923096,144.36973357200623
16,20,completed,226580,56750,0.8218252114795787,0.3246788870614136,143.9313929080963
18,10,completed,208827,52283,0.8143297065191681,0.29201313546960017,136.41680335998535
18,12,completed,208827,52283,0.814693600917014,0.32306366377308915,136.9537434577942
18,14,completed,208827,52283,0.8232064554866177,0.35093245928448025,137.4581995010376
18,16,completed,208827,52283,0.8183484652753771,0.3210228999587221,137.83561038970947
18,18,completed,208827,52283,0.8216599042957734,0.3484330840869559,136.91382217407227
18,20,completed,208827,52283,0.8217372318553158,0.31714765043563725,138.3582320213318
20,10,completed,191755,47972,0.826419878296146,0.34804786666127424,131.78686952590942
20,12,completed,191755,47972,0.832342799188641,0.3471328675840353,131.6674346923828
20,14,completed,191755,47972,0.8212068965517242,0.3437981725906224,131.5700078010559
20,16,completed,191755,47972,0.8213640973630831,0.3443053998514459,132.7558081150055
20,18,completed,191755,47972,0.8185192697768763,0.33083910488134477,132.50053596496582
20,20,completed,191755,47972,0.8174340770791075,0.3219704721446689,131.96524477005005
22,10,completed,175567,43894,0.8241648755149561,0.36497811647852124,126.29711318016052
22,12,completed,175567,43894,0.8284748343184667,0.3603738391282797,126.6078131198883
22,14,completed,175567,43894,0.8204986118574243,0.3739266228570183,126.56275248527527
22,16,completed,175567,43894,0.8276800107469103,0.3612435485988339,127.00298500061035
22,18,completed,175567,43894,0.831368663800824,0.38085280247358966,127.04004073143005
22,20,completed,175567,43894,0.8215844975819452,0.35601575633221044,126.88344955444336
24,10,completed,160314,40036,0.8137818740399385,0.3806261391401077,121.02057909965515
24,12,completed,160314,40036,0.8157296466973887,0.3647689270724547,121.81085276603699
24,14,completed,160314,40036,0.8153732718894009,0.36563533864492115,122.41853833198547
24,16,completed,160314,40036,0.8068018433179724,0.3763653391043783,122.36571478843689
24,18,completed,160314,40036,0.8138556067588325,0.3571583884773082,122.46776962280273
24,20,completed,160314,40036,0.8074961597542243,0.3892150465658475,122.2728271484375
26,10,completed,145941,36387,0.8097240302004686,0.40549283548145104,117.36848592758179
26,12,completed,145941,36387,0.8250065087216871,0.3961436134541282,117.90272498130798
26,14,completed,145941,36387,0.8118849258005727,0.4067324717615575,117.80576729774475
26,16,completed,145941,36387,0.8116506118198386,0.38128525769406796,117.77237701416016
26,18,completed,145941,36387,0.8108825826607654,0.3982093785875832,117.16204810142517
26,20,completed,145941,36387,0.8157120541525644,0.39799677081115287,118.39558696746826'''