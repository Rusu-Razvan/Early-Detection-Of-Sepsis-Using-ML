import boruta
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
from boruta import BorutaPy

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

        global_means = process.compute_global_means(train_patients)

        print("Computed global means\n")
        print(f"Global means:\n{global_means}\n")

        X_train, Y_train, group_patient_ids_train = process.create_windows(train_patients, global_means)

        np.save("X_train.npy", X_train)
        np.save("Y_train.npy", Y_train)
        np.save("group_patient_ids_train.npy", group_patient_ids_train)

        print("Created windows, X_train, Y_train with train patients")

        X_val, Y_val, group_patient_ids_val = process.create_windows(val_patients, global_means)

        np.save("X_val.npy", X_val)
        np.save("Y_val.npy", Y_val)
        np.save("group_patient_ids_val.npy", group_patient_ids_val)

        print("Created windows, X_val, Y_val with validation patients")

        X_test, Y_test, group_patient_ids_test = process.create_windows(test_patients, global_means)

        np.save("X_test.npy", X_test)
        np.save("Y_test.npy", Y_test)
        np.save("group_patient_ids_test.npy", group_patient_ids_test)

        print("Created windows, X_test, Y_test with test patients")

    return X_train, Y_train, X_val, Y_val, X_test, Y_test, group_patient_ids_train, group_patient_ids_val, group_patient_ids_test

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

    xgb = XgBoostModel(
        random_state=42, 
        n_estimators=250, 
        max_depth=20, 
        learning_rate=0.1, 
        subsample=1.0, 
        colsample_bytree=1.0
    )
    
    process = DataPreprocessor()

    data_dir = os.path.dirname(os.path.abspath(__file__))

    X_train, Y_train, X_val, Y_val, X_test, Y_test, group_patient_ids_train, group_patient_ids_val, group_patient_ids_test = create_and_load_model_data(data_dir, process)

    #FEATURE SELECTION USING BORUTA
    '''# RF rapid pentru Boruta
    rf_boruta = RandomForestClassifier(
    n_estimators=250,
    max_depth=30,
    min_samples_split=5,
    min_samples_leaf=20,
    class_weight='balanced_subsample',
    n_jobs=-1,
    random_state=42
    )

    boruta = BorutaPy(
    estimator=rf_boruta,
    n_estimators='auto',
    perc=90,        # mai permisiv decat 100 — pastreaza mai multe features
    max_iter=35,
    random_state=42,
    verbose=1
    )

    X_tune, _ , Y_tune, _ = train_test_split(X_train, Y_train, train_size=0.3, random_state=42, stratify=Y_train)

    boruta.fit(X_tune, Y_tune)

    # Features confirmate + tentative (cele nesigure)
    selected_features = boruta.support_ | boruta.support_weak_
    X_train_reduced = X_train[:, selected_features]
    X_val_reduced = X_val[:, selected_features]
    X_test_reduced = X_test[:, selected_features]
    '''

    rf.train(X_train, Y_train)
    rf.threshold = rf.find_optimal_threshold_patient_level(X_val, Y_val, group_patient_ids_val, consecutive_windows=2, target_recall=0.70)
    rf.evaluate(
        X_test,
        Y_test,
        group_patient_ids_test,
        consecutive_windows=2,
    )


    '''
    #BAYESIAN OPTIMIZATION FOR HYPERPARAMETER TUNING FOR RANDOM FOREST
    start = time.time()

    best_rf, best_params, best_pr_auc_score = rf.hyperparameter_tuning(
        X_train,
        Y_train,
        group_patient_ids_train,
        X_val,
        Y_val,
    )

    end = time.time()

    print(f"Hyperparameter tuning completed in {end - start:.2f} seconds.\n")

    print(f"Best hyperparameters: \n{best_params}\n")
    print(f"Best PR AUC Score from tuning: {best_pr_auc_score}\n")

    rf.model = best_rf
    '''



    '''FEATURE IMPORTANCE AND SELECTION USING sklearn's SelectFromModel'''
    '''rf.train(X_train, Y_train)
    
    feature_names = np.array(process.get_engineered_feature_names())
    
    feature_score_file = "feature_importance_scores.txt"
    feature_selection_file = "feature_selection_report.txt"

    feature_importances=rf.model.feature_importances_

    rf.write_feature_scores_to_file(feature_names=feature_names, filename=feature_score_file)

    selector, selected_feature_names, removed_feature_names = rf.feature_selection(
        X_train,
        Y_train,
        threshold='meadian', #tried to make a function to find the optimal threshold for this selection, but it didn't help the perfomance
        feature_names=feature_names,
    )

    print(f"Selected features: {len(selected_feature_names)} / {len(feature_names)}")
    print(f"Removed features: {len(removed_feature_names)}")

    rf.write_feature_selection_report_to_file(feature_names, selected_feature_names, removed_feature_names, filename=feature_selection_file)

    X_train_selected = selector.transform(X_train)
    X_val_selected = selector.transform(X_val)
    X_test_selected = selector.transform(X_test)
    
    rf.train(X_train_selected, Y_train)

    rf.threshold = rf.find_optimal_threshold_patient_level(X_val_selected, Y_val, group_patient_ids_val, consecutive_windows=2, target_recall=0.80)
    
    rf.evaluate(
        X_test_selected,
        Y_test,
        group_patient_ids_test,
        consecutive_windows=2,
    )
    '''

    #end = time.time()
    #print(f"RF tuning and evaluation completed in {end - start:.2f} seconds.\n")


    #PACIENT LEVEL AUROC = 0.7975
    #RECALL FOR CLASS 0 AND 1 DEPEND ON THE THRESHOLD(target_recall) AND NUMBER OF CONSECUTIVE WINDOWS
    # THE LOWER THE target_recall, the higher the recall for class 1, but also the higher the false positives 



if __name__ == "__main__":
    main()

#trec mai departe cu xgboost

'''
#SCORE FROM THE CURRENT VERSION - prediction_horizon = 12 (it was 6 before)

Loading precomputed data

Loaded precomputed data

Iteration: 1 / 35
Iteration: 2 / 35
Iteration: 3 / 35
Iteration: 4 / 35
Iteration: 5 / 35
Iteration: 6 / 35
Iteration: 7 / 35
Iteration: 8 / 35
Iteration: 9 / 35
Iteration: 10 / 35
Iteration: 11 / 35
Iteration: 12 / 35
Iteration: 13 / 35
Iteration: 14 / 35
Iteration: 15 / 35
Iteration: 16 / 35
Iteration: 17 / 35
Iteration: 18 / 35
Iteration: 19 / 35
Iteration: 20 / 35
Iteration: 21 / 35
Iteration: 22 / 35
Iteration: 23 / 35
Iteration: 24 / 35
Iteration: 25 / 35
Iteration: 26 / 35
Iteration: 27 / 35
Iteration: 28 / 35
Iteration: 29 / 35
Iteration: 30 / 35
Iteration: 31 / 35
Iteration: 32 / 35
Iteration: 33 / 35
Iteration: 34 / 35


BorutaPy finished running.

Iteration:      35 / 35
Confirmed:      289
Tentative:      8
Rejected:       113
[Parallel(n_jobs=-1)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=-1)]: Done  26 tasks      | elapsed:   16.6s
[Parallel(n_jobs=-1)]: Done 176 tasks      | elapsed:  1.4min
[Parallel(n_jobs=-1)]: Done 426 tasks      | elapsed:  3.4min
[Parallel(n_jobs=-1)]: Done 500 out of 500 | elapsed:  3.9min finished
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.1s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    0.5s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    1.3s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    1.5s finished
Optimal threshold for patient-level evaluation found at recall >= 0.7: 0.10270030796527863 with precision 0.13192612137203166 and recall 0.7017543859649122
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.1s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    0.5s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    1.1s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    1.3s finished
The threshold is set to 0.10270030796527863

Classification Report:
              precision    recall  f1-score   support

           0       0.99      0.80      0.89    159426
           1       0.05      0.57      0.09      2831

    accuracy                           0.80    162257
   macro avg       0.52      0.68      0.49    162257
weighted avg       0.97      0.80      0.87    162257

Confusion Matrix:
[[127941  31485]
 [  1228   1603]]
ROC AUC Score:
0.7663718222645464
PR AUC Score:
0.06283139421341838
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.1s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    0.5s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    1.2s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    1.4s finished

Patient-level evaluation:
Patients evaluated: 5829
Patient alert rule: 2 consecutive windows
Patient-level Classification Report:
              precision    recall  f1-score   support

           0       0.98      0.76      0.86      5542
           1       0.13      0.67      0.22       287

    accuracy                           0.76      5829
   macro avg       0.55      0.72      0.54      5829
weighted avg       0.94      0.76      0.83      5829

Patient-level Confusion Matrix:
[[4229 1313]
 [  94  193]]
Patient-level ROC AUC Score:
0.7923836600329193
Patient-level PR AUC Score:
0.2326186813833065
'''