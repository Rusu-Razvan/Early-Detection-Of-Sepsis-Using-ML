from Data.DataLoader import DataLoader
from Data.DataPreprocessing import DataPreprocessor
from MachineLearning.RandomForestModel import RandomForestModel
import os
import numpy as np
import time


def main():

    data_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(data_dir, "Data", "Dataset.csv")

    print(f"Path: {path}\n",)

    loader = DataLoader(path)
    process = DataPreprocessor()
    rf = RandomForestModel()

    precomputed_files = [
        "X_train.npy",
        "Y_train.npy",
        "X_val.npy",
        "Y_val.npy",
        "X_test.npy",
        "Y_test.npy",
        "group_patient_ids_train.npy"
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

        print("Created windows, X_train, Y_train with train patients")

        X_val, Y_val, group_patient_ids_val = process.create_windows(val_patients, global_means)

        print("Created windows, X_val, Y_val with validation patients")

        X_test, Y_test, group_patient_ids_test = process.create_windows(test_patients, global_means)

        print("Created windows, X_test, Y_test with test patients")

        np.save("X_train.npy", X_train)
        np.save("Y_train.npy", Y_train)
        np.save("X_val.npy", X_val)
        np.save("Y_val.npy", Y_val)
        np.save("X_test.npy", X_test)
        np.save("Y_test.npy", Y_test)
        np.save("group_patient_ids_train.npy", group_patient_ids_train)


    '''print("Train class distribution:")
    unique, counts = np.unique(Y_train, return_counts=True)
    print(dict(zip(unique, counts)))

    print("Test class distribution:")
    unique, counts = np.unique(Y_test, return_counts=True)
    print(dict(zip(unique, counts)))
    '''
    
    start = time.time()

    best_rf, best_params, best_pr_auc_score, best_threshold = rf.hyperparameter_tuning(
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
    print(f"Best validation threshold (recall-constrained PR): {best_threshold}\n")

    #rf.model = best_rf

    start = time.time()
    rf.train(X_train, Y_train)
    probs_val = rf.predict_probabilities(X_val)[:, 1]
    rf.threshold = rf.find_optimal_threshold(Y_val, probs_val)
    
    
    rf.evaluate(X_test, Y_test)

    end = time.time()
    print(f"Training and evaluation completed in {end - start:.2f} seconds.\n")


    #print("Created windows, X_test, Y_test with test patients")

    #print(f"X_train shape: {X_train.shape}")
    #print(f"y_train shape: {y_train.shape}")
    #print(f"X_train sample: {X_train[:3]}")
    #print(f"y_train sample: {y_train[:3]}")



if __name__ == "__main__":
    main()
