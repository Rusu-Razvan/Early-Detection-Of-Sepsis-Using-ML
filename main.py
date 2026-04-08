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
    print ("Feature importance (top 20):")
    
    for i, (feature, importance) in enumerate(sorted(feature_importance_dict.items(), key=lambda item: item[1], reverse=True)[:20]):
            print(f"{i+1}. {feature}: {importance}")
    '''
    feature_importance = sorted(np.array(list(feature_importance_dict.values())), reverse=True)
    feature_importance_names = [k for k, v in sorted(feature_importance_dict.items(), key=lambda item: item[1], reverse=True)]

    X_train_extended, _ = process.extend_important_features(X_train, feature_names, feature_importance_names)
    X_val_extended, _ = process.extend_important_features(X_val, feature_names, feature_importance_names)
    X_test_extended, _ = process.extend_important_features(X_test, feature_names, feature_importance_names)

    rf.train(X_train_extended, Y_train)

    rf.threshold = rf.find_optimal_threshold_patient_level(X_val_extended, Y_val, group_patient_ids_val, consecutive_windows=3, target_recall=0.80)
    
    print("Evaluation with 3 consecutive windows alert rule:\n")
    rf.evaluate(
        X_test_extended,
        Y_test,
        group_patient_ids_test,
        consecutive_windows=3,
    )


    rf.threshold = rf.find_optimal_threshold_patient_level(X_val_extended, Y_val, group_patient_ids_val, consecutive_windows=4, target_recall=0.80)
    print("\nEvaluation with 4 consecutive windows alert rule:\n")
    rf.evaluate(
        X_test_extended,
        Y_test,
        group_patient_ids_test,
        consecutive_windows=4,
    )
    '''
    rf.train(X_train, Y_train)

    rf.threshold = rf.find_optimal_threshold_patient_level(X_val, Y_val, group_patient_ids_val, consecutive_windows=3, target_recall=0.80)
    
    print("Evaluation with 3 consecutive windows alert rule:\n")
    rf.evaluate(
        X_test,
        Y_test,
        group_patient_ids_test,
        consecutive_windows=3,
    )


    rf.threshold = rf.find_optimal_threshold_patient_level(X_val, Y_val, group_patient_ids_val, consecutive_windows=4, target_recall=0.80)
    print("\nEvaluation with 4 consecutive windows alert rule:\n")
    rf.evaluate(
        X_test,
        Y_test,
        group_patient_ids_test,
        consecutive_windows=4,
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

The threshold is set to 0.10662604123353958

Classification Report:
              precision    recall  f1-score   support

           0       0.98      0.68      0.80    103505
           1       0.07      0.71      0.13      3711

    accuracy                           0.68    107216
   macro avg       0.53      0.70      0.47    107216
weighted avg       0.95      0.68      0.78    107216

Confusion Matrix:
[[70286 33219]
 [ 1071  2640]]
ROC AUC Score:
0.762287644000707
PR AUC Score:
0.11806662799792261
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.1s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    0.6s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    1.4s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    1.6s finished

Patient-level evaluation:
Patients evaluated: 4819
Patient alert rule: 3 consecutive windows
Patient-level Classification Report:
              precision    recall  f1-score   support

           0       0.98      0.71      0.82      4583
           1       0.12      0.74      0.20       236

    accuracy                           0.71      4819
   macro avg       0.55      0.72      0.51      4819
weighted avg       0.94      0.71      0.79      4819

Patient-level Confusion Matrix:
[[3245 1338]
 [  61  175]]
Patient-level ROC AUC Score:
0.8186952887790915
Patient-level PR AUC Score:
0.2835171699973188
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.1s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    0.6s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    1.4s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    1.6s finished
Optimal threshold for patient-level evaluation found at recall >= 0.8: 0.10174877941608429 with precision 0.12246192893401016 and recall 0.8008298755186722

Evaluation with 4 consecutive windows alert rule:

[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.1s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    0.5s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    1.3s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    1.5s finished
The threshold is set to 0.10174877941608429

Classification Report:
              precision    recall  f1-score   support

           0       0.99      0.66      0.79    103505
           1       0.07      0.73      0.13      3711

    accuracy                           0.66    107216
   macro avg       0.53      0.69      0.46    107216
weighted avg       0.95      0.66      0.76    107216

Confusion Matrix:
[[67860 35645]
 [ 1007  2704]]
ROC AUC Score:
0.762287644000707
PR AUC Score:
0.11806662799792261
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.1s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    0.6s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    1.3s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    1.6s finished

Patient-level evaluation:
Patients evaluated: 4819
Patient alert rule: 4 consecutive windows
Patient-level Classification Report:
              precision    recall  f1-score   support

           0       0.98      0.71      0.82      4583
           1       0.12      0.75      0.20       236

    accuracy                           0.71      4819
   macro avg       0.55      0.73      0.51      4819
weighted avg       0.94      0.71      0.79      4819

Patient-level Confusion Matrix:
[[3240 1343]
 [  60  176]]
Patient-level ROC AUC Score:
0.8181812298213368
Patient-level PR AUC Score:
0.29091131193483727

'''