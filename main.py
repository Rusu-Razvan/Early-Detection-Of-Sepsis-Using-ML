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

window__size = 12 + extend important features used (although it seems redunant; lots of linear dependencies)

Loading precomputed data

Loaded precomputed data

[Parallel(n_jobs=-1)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=-1)]: Done  26 tasks      | elapsed:   16.1s
[Parallel(n_jobs=-1)]: Done 176 tasks      | elapsed:  1.4min
[Parallel(n_jobs=-1)]: Done 426 tasks      | elapsed:  3.3min
[Parallel(n_jobs=-1)]: Done 500 out of 500 | elapsed:  3.9min finished
Extended features: 451 -> 499 columns
Important base features extended: 8 features
New aggregations per feature: CV, Kurtosis_robust, Skewness_robust, Autocorr_proxy, Log_entropy, Peak_to_last (6 total)
Extended features: 451 -> 499 columns
Important base features extended: 8 features
New aggregations per feature: CV, Kurtosis_robust, Skewness_robust, Autocorr_proxy, Log_entropy, Peak_to_last (6 total)
Extended features: 451 -> 499 columns
Important base features extended: 8 features
New aggregations per feature: CV, Kurtosis_robust, Skewness_robust, Autocorr_proxy, Log_entropy, Peak_to_last (6 total)
[Parallel(n_jobs=-1)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=-1)]: Done  26 tasks      | elapsed:   17.4s
[Parallel(n_jobs=-1)]: Done 176 tasks      | elapsed:  1.5min
[Parallel(n_jobs=-1)]: Done 426 tasks      | elapsed:  3.5min
[Parallel(n_jobs=-1)]: Done 500 out of 500 | elapsed:  4.1min finished
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.2s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    0.9s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    2.2s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    2.6s finished
Optimal threshold for patient-level evaluation found at recall >= 0.8: 0.08413825184106827 with precision 0.11377245508982035 and recall 0.8
Evaluation with 3 consecutive windows alert rule:

[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.2s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    1.0s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    2.3s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    2.7s finished
The threshold is set to 0.08413825184106827

Classification Report:
              precision    recall  f1-score   support

           0       0.99      0.69      0.81    159426
           1       0.04      0.71      0.07      2831

    accuracy                           0.69    162257
   macro avg       0.52      0.70      0.44    162257
weighted avg       0.98      0.69      0.80    162257

Confusion Matrix:
[[109810  49616]
 [   831   2000]]
ROC AUC Score:
0.7654968535722222
PR AUC Score:
0.06494099150587213
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.2s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    0.9s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    2.3s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    2.7s finished

Patient-level evaluation:
Patients evaluated: 5829
Patient alert rule: 3 consecutive windows
Patient-level Classification Report:
              precision    recall  f1-score   support

           0       0.98      0.68      0.80      5542
           1       0.11      0.73      0.18       287

    accuracy                           0.68      5829
   macro avg       0.54      0.71      0.49      5829
weighted avg       0.94      0.68      0.77      5829

Patient-level Confusion Matrix:
[[3767 1775]
 [  77  210]]
Patient-level ROC AUC Score:
0.8009951249690359
Patient-level PR AUC Score:
0.23436646082668958
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.2s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    1.0s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    2.3s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    2.7s finished
Optimal threshold for patient-level evaluation found at recall >= 0.8: 0.08382155001163483 with precision 0.12006319115323855 and recall 0.8

Evaluation with 4 consecutive windows alert rule:

[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.2s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    1.0s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    2.3s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    2.6s finished
The threshold is set to 0.08382155001163483

Classification Report:
              precision    recall  f1-score   support

           0       0.99      0.69      0.81    159426
           1       0.04      0.71      0.07      2831

    accuracy                           0.69    162257
   macro avg       0.52      0.70      0.44    162257
weighted avg       0.98      0.69      0.80    162257

Confusion Matrix:
[[109544  49882]
 [   828   2003]]
ROC AUC Score:
0.7654968535722222
PR AUC Score:
0.06494099150587213
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.2s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    1.0s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    2.2s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    2.6s finished

Patient-level evaluation:
Patients evaluated: 5829
Patient alert rule: 4 consecutive windows
Patient-level Classification Report:
              precision    recall  f1-score   support

           0       0.98      0.70      0.82      5542
           1       0.11      0.71      0.19       287

    accuracy                           0.70      5829
   macro avg       0.54      0.71      0.50      5829
weighted avg       0.94      0.70      0.79      5829

Patient-level Confusion Matrix:
[[3881 1661]
 [  83  204]]
Patient-level ROC AUC Score:
0.8030139184208773
Patient-level PR AUC Score:
0.23436634886304775






window_size = 18 + did not use extended features function 

[Parallel(n_jobs=-1)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=-1)]: Done  26 tasks      | elapsed:   12.2s
[Parallel(n_jobs=-1)]: Done 176 tasks      | elapsed:  1.1min
[Parallel(n_jobs=-1)]: Done 426 tasks      | elapsed:  2.5min
[Parallel(n_jobs=-1)]: Done 500 out of 500 | elapsed:  2.9min finished
Feature importance (top 20):
1. Lactate_min: 0.005891314024082294
2. Lactate_mean: 0.005319045895716546
3. Calcium_min: 0.005192620328059341
4. RespRatio_min: 0.005128362703757121
5. Temp_max: 0.0051041459903751404
6. Phosphate_max: 0.004868974301911942
7. RespRatio_mean: 0.004845035565728761
8. Resp_mean: 0.004842400344546947
9. Metabolic_max: 0.0048351385040157355
10. BUN_last: 0.004782019732895303
11. BUN_min: 0.004759222915546979
12. pH_min: 0.00474648827087602
13. Phosphate_mean: 0.00473703423847792
14. RespRatio_median: 0.00473674361881218
15. Lactate_max: 0.004720633144513001
16. WBC_mean: 0.004717679243815425
17. WBC_min: 0.0047043838350746625
18. Hgb_max: 0.004674841828188365
19. WBC_last: 0.0046568676821102896
20. BUN_mean: 0.004623286923697533
[Parallel(n_jobs=-1)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=-1)]: Done  26 tasks      | elapsed:   12.7s
[Parallel(n_jobs=-1)]: Done 176 tasks      | elapsed:  1.1min
[Parallel(n_jobs=-1)]: Done 426 tasks      | elapsed:  2.5min
[Parallel(n_jobs=-1)]: Done 500 out of 500 | elapsed:  3.0min finished
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.1s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    0.7s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    1.6s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    1.9s finished
Optimal threshold for patient-level evaluation found at recall >= 0.8: 0.08310698717832565 with precision 0.11542792792792793 and recall 0.80078125
Evaluation with 3 consecutive windows alert rule:

[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.1s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    0.7s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    1.6s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    1.9s finished
The threshold is set to 0.08310698717832565

Classification Report:
              precision    recall  f1-score   support

           0       0.99      0.67      0.80    125496
           1       0.04      0.73      0.08      2586

    accuracy                           0.67    128082
   macro avg       0.52      0.70      0.44    128082
weighted avg       0.97      0.67      0.79    128082

Confusion Matrix:
[[84466 41030]
 [  703  1883]]
ROC AUC Score:
0.7668841467836753
PR AUC Score:
0.07673571538774118
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.1s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    0.7s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    1.6s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    1.9s finished

Patient-level evaluation:
Patients evaluated: 5418
Patient alert rule: 3 consecutive windows
Patient-level Classification Report:
              precision    recall  f1-score   support

           0       0.98      0.69      0.81      5166
           1       0.11      0.75      0.19       252

    accuracy                           0.70      5418
   macro avg       0.55      0.72      0.50      5418
weighted avg       0.94      0.70      0.78      5418

Patient-level Confusion Matrix:
[[3583 1583]
 [  62  190]]
Patient-level ROC AUC Score:
0.8206888446435485
Patient-level PR AUC Score:
0.27786289301360584
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.1s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    0.7s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    1.6s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    1.9s finished
Optimal threshold for patient-level evaluation found at recall >= 0.8: 0.0807223692536354 with precision 0.11774842044801838 and recall 0.80078125

Evaluation with 4 consecutive windows alert rule:

[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.1s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    0.7s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    1.6s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    1.9s finished
The threshold is set to 0.0807223692536354

Classification Report:
              precision    recall  f1-score   support

           0       0.99      0.66      0.79    125496
           1       0.04      0.74      0.08      2586

    accuracy                           0.66    128082
   macro avg       0.52      0.70      0.44    128082
weighted avg       0.97      0.66      0.78    128082

Confusion Matrix:
[[82675 42821]
 [  668  1918]]
ROC AUC Score:
0.7668841467836753
PR AUC Score:
0.07673571538774118
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.1s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    0.7s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    1.6s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    1.9s finished

Patient-level evaluation:
Patients evaluated: 5418
Patient alert rule: 4 consecutive windows
Patient-level Classification Report:
              precision    recall  f1-score   support

           0       0.98      0.70      0.82      5166
           1       0.11      0.74      0.19       252

    accuracy                           0.70      5418
   macro avg       0.54      0.72      0.50      5418
weighted avg       0.94      0.70      0.79      5418

Patient-level Confusion Matrix:
[[3613 1553]
 [  66  186]]
Patient-level ROC AUC Score:
0.81911260439135
Patient-level PR AUC Score:
0.2793236760411604

'''