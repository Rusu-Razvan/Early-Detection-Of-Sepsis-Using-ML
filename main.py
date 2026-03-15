from Data.DataLoader import DataLoader
from Data.DataPreprocessing import DataPreprocessor
from MachineLearning.RandomForestModel import RandomForestModel
import os
import numpy as np


def main():

    data_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(data_dir, "Data", "Dataset.csv")

    print(f"Path: {path}\n",)

    loader = DataLoader(path)
    process = DataPreprocessor()
    rf = RandomForestModel()

    if os.path.exists("X_train.npy"):
        print("Loading precomputed data\n")
        X_train = np.load("X_train.npy")
        Y_train = np.load("Y_train.npy")
        X_test = np.load("X_test.npy")
        Y_test = np.load("Y_test.npy")

        print("Loaded precomputed data\n")

    else:
        print("Computing data\n")

        patients = loader.load_all_patients()
    
        print(f"Loaded {len(patients)} patients.\n")

        train_patients, test_patients = process.split_patiens(patients)

        print("Split the patients\n")

        global_means = process.compute_global_means(train_patients)

        print("Computed global means\n")
        print(f"Global means:\n{global_means}\n")

        X_train, Y_train = process.create_windows(train_patients, global_means)

        print("Created windows, X_train, Y_train with train patients")

        X_test, Y_test = process.create_windows(test_patients, global_means)

        print("Created windows, X_test, Y_test with test patients")

        np.save("X_train.npy", X_train)
        np.save("Y_train.npy", Y_train)
        np.save("X_test.npy", X_test)
        np.save("Y_test.npy", Y_test)


    print("Train class distribution:")
    unique, counts = np.unique(Y_train, return_counts=True)
    print(dict(zip(unique, counts)))

    print("Test class distribution:")
    unique, counts = np.unique(Y_test, return_counts=True)
    print(dict(zip(unique, counts)))

    
    rf.train(X_train, Y_train)
    rf.evaluate(X_test, Y_test)


    #print("Created windows, X_test, Y_test with test patients")

    #print(f"X_train shape: {X_train.shape}")
    #print(f"y_train shape: {y_train.shape}")
    #print(f"X_train sample: {X_train[:3]}")
    #print(f"y_train sample: {y_train[:3]}")



if __name__ == "__main__":
    main()
