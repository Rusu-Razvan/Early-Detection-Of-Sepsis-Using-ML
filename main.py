from Data.DataLoader import DataLoader
from Data.DataPreprocessing import DataPreprocessor
from MachineLearning.RandomForestModel import RandomForestModel
from MachineLearning.XGBoostModel import XgBoostModel
import os
import numpy as np
import time


def main():

    data_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(data_dir, "Data", "Dataset.csv")

    print(f"Path: {path}\n",)

    loader = DataLoader(path)
    process = DataPreprocessor()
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



    '''
    print("Train class distribution:")
    unique, counts = np.unique(Y_train, return_counts=True)
    print(dict(zip(unique, counts)))

    print("Test class distribution:")
    unique, counts = np.unique(Y_test, return_counts=True)
    print(dict(zip(unique, counts)))
    '''
    
    
    '''
    #BAYESIAN OPTIMIZATION FOR HYPERPARAMETER TUNING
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


    counts = np.bincount(Y_train)
    w_class = np.where(Y_train == 1, counts[0] / counts[1], 1.0)

    # optional: patient balancing -> a doua rulare 
    g_train = group_patient_ids_train
    n_per_patient = {pid: np.sum(g_train == pid) for pid in np.unique(g_train)}
    w_patient = np.array([1.0 / n_per_patient[pid] for pid in g_train])

    w = w_class * w_patient  # sau w_class pt prima rulare
    rf.model.fit(X_train, Y_train, sample_weight=w)

    #rf.train(X_train, Y_train)
    rf.threshold = rf.find_optimal_threshold(rf.model, X_val, Y_val, target_recall=0.80)
    rf.evaluate(X_test, Y_test, group_patient_ids_test)
    
    #xgb.train(X_train, Y_train)
    #xgb.evaluate(X_test, Y_test)

    #end = time.time()
    #print(f"RF tuning and evaluation completed in {end - start:.2f} seconds.\n")


if __name__ == "__main__":
    main()


'''
#SCORE FROM THE CURRENT VERSION
The threshold is set to 0.15106386259643173

Classification Report:
              precision    recall  f1-score   support

           0       1.00      0.44      0.61    160901
           1       0.01      0.76      0.02      1356

    accuracy                           0.44    162257
   macro avg       0.50      0.60      0.32    162257
weighted avg       0.99      0.44      0.60    162257

Confusion Matrix:
[[70717 90184]
 [  322  1034]]
ROC AUC Score:
0.662896651633879
PR AUC Score:
0.018148517371958515

Patient-level evaluation:
Patients evaluated: 5829
Patient-level Classification Report:
              precision    recall  f1-score   support

           0       0.97      0.18      0.30      5542
           1       0.05      0.89      0.10       287

    accuracy                           0.21      5829
   macro avg       0.51      0.53      0.20      5829
weighted avg       0.92      0.21      0.29      5829

Patient-level Confusion Matrix:
[[ 983 4559]
 [  33  254]]
Patient-level ROC AUC Score:
0.6406673398073879
Patient-level PR AUC Score:
0.11358030949735501



A DOUA RULARE CU CLAS WEIGHTS SI PATIENT BALANCING
Validation AUROC: 0.6763
Validation AUPRC: 0.0167
Validation Recall: 0.7994
Validation Brier:  0.0295
Optimal threshold found at recall >= 0.8: 0.09543943788199356 with precision 0.012141805664700219 and recall 0.8001458789204959
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.1s
[Parallel(n_jobs=12)]: Done 176 tasks      | elapsed:    0.9s
[Parallel(n_jobs=12)]: Done 426 tasks      | elapsed:    2.3s
[Parallel(n_jobs=12)]: Done 500 out of 500 | elapsed:    2.7s finished
The threshold is set to 0.09543943788199356

Classification Report:
              precision    recall  f1-score   support

           0       1.00      0.45      0.62    160901
           1       0.01      0.76      0.02      1356

    accuracy                           0.45    162257
   macro avg       0.50      0.60      0.32    162257
weighted avg       0.99      0.45      0.61    162257

Confusion Matrix:
[[71908 88993]
 [  326  1030]]
ROC AUC Score:
0.6514777615044954
PR AUC Score:
0.01622496061441585

Patient-level evaluation:
Patients evaluated: 5829
Patient-level Classification Report:
              precision    recall  f1-score   support

           0       0.97      0.16      0.27      5542
           1       0.05      0.90      0.10       287

    accuracy                           0.19      5829
   macro avg       0.51      0.53      0.18      5829
weighted avg       0.92      0.19      0.26      5829

Patient-level Confusion Matrix:
[[ 866 4676]
 [  30  257]]
Patient-level ROC AUC Score:
0.6322218547751286
Patient-level PR AUC Score:
0.11244666913398621
'''