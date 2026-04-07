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

    feature_names = process.get_engineered_feature_names()

    rf.train(X_train, Y_train)

    feature_importance_dict = rf.get_feature_importance(feature_names)

    feature_importance = sorted(np.array(list(feature_importance_dict.values())), reverse=True)
    feature_importance_names = [k for k, v in sorted(feature_importance_dict.items(), key=lambda item: item[1], reverse=True)]

    X_train_extended, _ = process.extend_important_features(X_train, feature_names, feature_importance_names)
    X_val_extended, _ = process.extend_important_features(X_val, feature_names, feature_importance_names)
    X_test_extended, _ = process.extend_important_features(X_test, feature_names, feature_importance_names)

    rf.train(X_train_extended, Y_train)

    rf.threshold = rf.find_optimal_threshold_patient_level(X_val_extended, Y_val, group_patient_ids_val, consecutive_windows=2, target_recall=0.70)
    
    print("Evaluation with 2 consecutive windows alert rule:\n")
    rf.evaluate(
        X_test_extended,
        Y_test,
        group_patient_ids_test,
        consecutive_windows=2,
    )


    rf.threshold = rf.find_optimal_threshold_patient_level(X_val_extended, Y_val, group_patient_ids_val, consecutive_windows=1, target_recall=0.70)
    print("\nEvaluation with 1 consecutive windows alert rule:\n")
    rf.evaluate(
        X_test_extended,
        Y_test,
        group_patient_ids_test,
        consecutive_windows=1,
    )

    

    #end = time.time()
    #print(f"RF tuning and evaluation completed in {end - start:.2f} seconds.\n")


    #PACIENT LEVEL AUROC = 0.7975
    #RECALL FOR CLASS 0 AND 1 DEPEND ON THE THRESHOLD(target_recall) AND NUMBER OF CONSECUTIVE WINDOWS
    # THE LOWER THE target_recall, the higher the recall for class 1, but also the higher the false positives 



if __name__ == "__main__":
    main()

#trec mai departe cu xgboost

'''
#SCORE FROM THE CURRENT VERSION 


Loading precomputed data

Loaded precomputed data

[Parallel(n_jobs=-1)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=-1)]: Done  26 tasks      | elapsed:   17.3s
[Parallel(n_jobs=-1)]: Done 176 tasks      | elapsed:  1.5min
[Parallel(n_jobs=-1)]: Done 426 tasks      | elapsed:  3.7min
[Parallel(n_jobs=-1)]: Done 500 out of 500 | elapsed:  4.3min finished
Extended features: 410 -> 428 columns
Important base features extended: ['Lactate', 'Temp', 'Resp', 'RespRatio', 'Phosphate', 'BUN']
Extended features: 410 -> 428 columns
Important base features extended: ['Lactate', 'Temp', 'Resp', 'RespRatio', 'Phosphate', 'BUN']
Extended features: 410 -> 428 columns
Important base features extended: ['Lactate', 'Temp', 'Resp', 'RespRatio', 'Phosphate', 'BUN']
[Parallel(n_jobs=-1)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=-1)]: Done  26 tasks      | elapsed:   18.9s
[Parallel(n_jobs=-1)]: Done 176 tasks      | elapsed:  1.6min
[Parallel(n_jobs=-1)]: Done 426 tasks      | elapsed:  3.9min
[Parallel(n_jobs=-1)]: Done 500 out of 500 | elapsed:  4.5min finished
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.2s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    1.0s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    2.4s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    2.7s finished
Optimal threshold for patient-level evaluation found at recall >= 0.7: 0.11098168045282364 with precision 0.13951890034364262 and recall 0.712280701754386
Evaluation with 2 consecutive windows alert rule:

[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.2s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    1.0s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    2.4s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    2.8s finished
The threshold is set to 0.11098168045282364

Classification Report:
              precision    recall  f1-score   support

           0       0.99      0.81      0.89    159426
           1       0.05      0.56      0.09      2831

    accuracy                           0.80    162257
   macro avg       0.52      0.69      0.49    162257
weighted avg       0.97      0.80      0.88    162257

Confusion Matrix:
[[129014  30412]
 [  1235   1596]]
ROC AUC Score:
0.768516535143299
PR AUC Score:
0.06249321769646235
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.2s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    1.0s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    2.3s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    2.7s finished

Patient-level evaluation:
Patients evaluated: 5829
Patient alert rule: 2 consecutive windows
Patient-level Classification Report:
              precision    recall  f1-score   support

           0       0.98      0.77      0.86      5542
           1       0.13      0.66      0.22       287

    accuracy                           0.77      5829
   macro avg       0.55      0.72      0.54      5829
weighted avg       0.94      0.77      0.83      5829

Patient-level Confusion Matrix:
[[4289 1253]
 [  97  190]]
Patient-level ROC AUC Score:
0.7991586579267349
Patient-level PR AUC Score:
0.23670734312842967
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.2s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    1.0s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    2.3s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    2.7s finished
Optimal threshold for patient-level evaluation found at recall >= 0.7: 0.11813071370124817 with precision 0.13750850918992513 and recall 0.7087719298245614

Evaluation with 1 consecutive windows alert rule:

[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.2s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    1.0s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    2.4s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    2.8s finished
The threshold is set to 0.11813071370124817

Classification Report:
              precision    recall  f1-score   support

           0       0.99      0.83      0.91    159426
           1       0.05      0.51      0.09      2831

    accuracy                           0.83    162257
   macro avg       0.52      0.67      0.50    162257
weighted avg       0.97      0.83      0.89    162257

Confusion Matrix:
[[133065  26361]
 [  1384   1447]]
ROC AUC Score:
0.768516535143299
PR AUC Score:
0.06249321769646235
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.1s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    0.9s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    2.4s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    2.8s finished

Patient-level evaluation:
Patients evaluated: 5829
Patient alert rule: 1 consecutive windows
Patient-level Classification Report:
              precision    recall  f1-score   support

           0       0.98      0.76      0.86      5542
           1       0.13      0.67      0.22       287

    accuracy                           0.76      5829
   macro avg       0.55      0.72      0.54      5829
weighted avg       0.94      0.76      0.83      5829

Patient-level Confusion Matrix:
[[4237 1305]
 [  94  193]]
Patient-level ROC AUC Score:
0.7984488423530419
Patient-level PR AUC Score:
0.23608406085216602
'''