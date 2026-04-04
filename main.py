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
    rf = RandomForestModel(n_estimators = 150, 
        max_depth = 34,
        class_weight = 'balanced_subsample',
        min_samples_split = 3, #5
        min_samples_leaf = 15, #22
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


    rf.train(X_train, Y_train)
    rf.threshold = rf.find_optimal_threshold(rf.model, X_val, Y_val, target_recall=0.80)
    rf.evaluate(X_test, Y_test)
    
    #xgb.train(X_train, Y_train)
    #xgb.evaluate(X_test, Y_test)

    #end = time.time()
    #print(f"RF tuning and evaluation completed in {end - start:.2f} seconds.\n")


if __name__ == "__main__":
    main()


'''
#SCORE FROM THE CURRENT VERSION 

Loading precomputed data

Loaded precomputed data

[Parallel(n_jobs=-1)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=-1)]: Done  26 tasks      | elapsed:   14.9s
[Parallel(n_jobs=-1)]: Done 150 out of 150 | elapsed:  1.1min finished
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.1s
[Parallel(n_jobs=12)]: Done 150 out of 150 | elapsed:    0.7s finished
Validation AUROC: 0.7563
Validation AUPRC: 0.0275
Validation Recall: 0.7994
Validation Brier:  0.0100
Optimal threshold found at recall >= 0.8: 0.03184143016078347 with precision 0.01536220924533322 and recall 0.8001458789204959
[Parallel(n_jobs=12)]: Using backend ThreadingBackend with 12 concurrent workers.
[Parallel(n_jobs=12)]: Done  26 tasks      | elapsed:    0.1s
[Parallel(n_jobs=12)]: Done 150 out of 150 | elapsed:    0.7s finished
The threshold is set to 0.03184143016078347

Classification Report:
              precision    recall  f1-score   support

           0       1.00      0.57      0.73    160901
           1       0.01      0.77      0.03      1356

    accuracy                           0.58    162257
   macro avg       0.51      0.67      0.38    162257
weighted avg       0.99      0.58      0.72    162257

Confusion Matrix:
[[92395 68506]
 [  317  1039]]
ROC AUC Score:
0.735685872378807
PR AUC Score:
0.027510858654263975'''