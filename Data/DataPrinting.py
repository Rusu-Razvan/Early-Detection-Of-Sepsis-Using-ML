from DataLoader import DataLoader
from DataPreprocessing import DataPreprocessor
import os

#Temporary file to test functionalities


data_dir = os.path.dirname(os.path.abspath(__file__))
path = os.path.join(data_dir, "Dataset.csv")

print(f"Path: {path}\n",)

def main():
    loader = DataLoader(path)
    process = DataPreprocessor()

    patients = loader.load_all_patients()
    
    print(f"Loaded {len(patients)} patients.\n")

    train_patients, test_patients = process.split_patiens(patients)

    print("Split the patients\n")

    global_means = process.compute_global_means(train_patients)

    print("Computed global means\n")
    print(f"Global means:\n{global_means}\n")

    X_train, y_train = process.create_windows(train_patients, global_means)

    print("Created windows, X_train, Y_train with train patients")

    #X_test, y_test = process.create_windows(test_patients, global_means)

    #print("Created windows, X_test, Y_test with test patients")

    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"X_train sample: {X_train[:3]}")
    print(f"y_train sample: {y_train[:3]}")



if __name__ == "__main__":
    main()
