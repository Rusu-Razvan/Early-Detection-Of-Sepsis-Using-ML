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

Creating windows for patients.

Windowing summary: input_patients=28234, patients_with_windows=27890, excluded_patients=344, total_windows=513253
Exclusion reasons: insufficient_history=0, onset_too_early=344
Train patient coverage: input=28234, with_windows=27890, excluded=344
Created windows, X_train, Y_train with train patients
Creating windows for patients.

Windowing summary: input_patients=6051, patients_with_windows=5972, excluded_patients=79, total_windows=108402
Exclusion reasons: insufficient_history=0, onset_too_early=79
Validation patient coverage: input=6051, with_windows=5972, excluded=79
Created windows, X_val, Y_val with validation patients
Creating windows for patients.

Windowing summary: input_patients=6051, patients_with_windows=5972, excluded_patients=79, total_windows=108369
Exclusion reasons: insufficient_history=0, onset_too_early=79
Test patient coverage: input=6051, with_windows=5972, excluded=79
Created windows, X_test, Y_test with test patients
[Parallel(n_jobs=-1)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=-1)]: Done  26 tasks      | elapsed:   10.4s
[Parallel(n_jobs=-1)]: Done 176 tasks      | elapsed:   55.0s
[Parallel(n_jobs=-1)]: Done 426 tasks      | elapsed:  2.2min
[Parallel(n_jobs=-1)]: Done 500 out of 500 | elapsed:  2.6min finished
Feature importance (top 20):
1. Lactate_min: 0.005539718739717602
2. RespRatio_min: 0.005217581228982237
3. Calcium_min: 0.005163587795788736
4. Phosphate_max: 0.0051463296752908595
5. Lactate_max: 0.005116761760814423
6. Metabolic_max: 0.0049402822837703725
7. Hgb_max: 0.004839150145427896
8. pH_min: 0.004731824224179443
9. Temp_max: 0.0046759094825580515
10. RespRatio_mean: 0.0046641155534066555
11. Resp_mean: 0.004646731075740102
12. WBC_min: 0.004637324426528542
13. Lactate_mean: 0.004582643648240264
14. Metabolic_last: 0.004578860465247573
15. BUN_mean: 0.004564049922230232
16. Metabolic_mean: 0.004497159531696391
17. WBC_mean: 0.0044869296442256925
18. Phosphate_median: 0.004428664022698708
19. WBC_last: 0.004425059536179235
20. Age_slope: 0.004414916827004224
[Parallel(n_jobs=-1)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=-1)]: Done  26 tasks      | elapsed:   11.4s
[Parallel(n_jobs=-1)]: Done 176 tasks      | elapsed:   57.6s
[Parallel(n_jobs=-1)]: Done 426 tasks      | elapsed:  2.3min
[Parallel(n_jobs=-1)]: Done 500 out of 500 | elapsed:  2.6min finished
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.1s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    0.6s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    1.4s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    1.6s finished
Optimal threshold for patient-level evaluation found at recall >= 0.8: 0.1321285516023636 with precision 0.15164147993746743 and recall 0.8060941828254847
Evaluation with 3 consecutive windows alert rule:

[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.1s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    0.6s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    1.4s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    1.7s finished
The threshold is set to 0.1321285516023636

Classification Report:
              precision    recall  f1-score   support

           0       0.98      0.76      0.85    104533
           1       0.09      0.63      0.15      3836

    accuracy                           0.75    108369
   macro avg       0.53      0.69      0.50    108369
weighted avg       0.95      0.75      0.83    108369

Confusion Matrix:
[[78927 25606]
 [ 1405  2431]]
ROC AUC Score:
0.7641860845176971
PR AUC Score:
0.13112395516276165
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.1s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    0.6s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    1.4s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    1.6s finished

Patient-level evaluation:
Patients evaluated: 5972
Patient alert rule: 3 consecutive windows
Patient-level Classification Report:
              precision    recall  f1-score   support

           0       0.96      0.82      0.88      5611
           1       0.14      0.45      0.21       361

    accuracy                           0.79      5972
   macro avg       0.55      0.63      0.55      5972
weighted avg       0.91      0.79      0.84      5972

Patient-level Confusion Matrix:
[[4585 1026]
 [ 200  161]]
Patient-level ROC AUC Score:
0.8309893852153294
Patient-level PR AUC Score:
0.33585864642451185
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.1s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    0.6s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    1.6s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    1.8s finished
Optimal threshold for patient-level evaluation found at recall >= 0.8: 0.13165642321109772 with precision 0.1557112068965517 and recall 0.8005540166204986

Evaluation with 4 consecutive windows alert rule:

[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.1s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    0.6s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    1.5s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    1.7s finished
The threshold is set to 0.13165642321109772

Classification Report:
              precision    recall  f1-score   support

           0       0.98      0.75      0.85    104533
           1       0.09      0.64      0.15      3836

    accuracy                           0.75    108369
   macro avg       0.53      0.69      0.50    108369
weighted avg       0.95      0.75      0.83    108369

Confusion Matrix:
[[78744 25789]
 [ 1398  2438]]
ROC AUC Score:
0.7641860845176971
PR AUC Score:
0.13112395516276165
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.1s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    0.6s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    1.4s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    1.6s finished

Patient-level evaluation:
Patients evaluated: 5972
Patient alert rule: 4 consecutive windows
Patient-level Classification Report:
              precision    recall  f1-score   support

           0       0.96      0.83      0.89      5611
           1       0.14      0.43      0.21       361

    accuracy                           0.81      5972
   macro avg       0.55      0.63      0.55      5972
weighted avg       0.91      0.81      0.85      5972

Patient-level Confusion Matrix:
[[4673  938]
 [ 207  154]]
Patient-level ROC AUC Score:
0.8309498901791148
Patient-level PR AUC Score:
0.33508004053372675

'''