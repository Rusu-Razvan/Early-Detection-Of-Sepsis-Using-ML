import numpy as np
import pandas as pd
from .DataLoader import PatientRecord, FEATURE_COLUMNS
from typing import List, Tuple, Dict, Optional
from sklearn.model_selection import train_test_split




class DataPreprocessor:

    def __init__(self, window_size = 6):
        self.window_size = window_size




    def split_patiens(self, patients: Dict[str, PatientRecord], test_size: float = 0.2, random_state: int = 42
                      ) -> Tuple[List[PatientRecord], List[PatientRecord]]:
        
        patient_list = list(patients.values())
        labels_per_patient = [patient.has_sepsis() for patient in patient_list]
        train_patients, test_patients = train_test_split(patient_list, test_size=test_size, random_state=random_state, stratify=labels_per_patient)

        return train_patients, test_patients
    



    def compute_global_means(self, train_patients: List[PatientRecord]) -> pd.Series:
        combined = pd.concat([patient.data for patient in train_patients], ignore_index=True)
        return combined[FEATURE_COLUMNS].mean()




    def fill_missing_values(self, df: pd.DataFrame, global_means: Optional[pd.Series] = None) -> pd.DataFrame:
        
        df = df.ffill().bfill()
        
        if df["Gender"].mode().empty:
            df["Gender"] = df["Gender"].fillna(0)
        else:
            df["Gender"] = df["Gender"].fillna(df["Gender"].mode()[0])


        if global_means is not None and not global_means.empty:
            df = df.fillna(global_means)
        return df




    def create_windows(self, patients: List[PatientRecord], global_means: Optional[pd.Series] = None) -> Tuple[np.ndarray, np.ndarray]:

        print("Creating windows for patients.\n")

        X = []
        Y = []

        for patient in patients:

            print(f"Processing patient {patient.patient_id} ")

            df = patient.data.copy()
            df = self.fill_missing_values(df, global_means)

            features = df[FEATURE_COLUMNS].to_numpy()
            labels = df["SepsisLabel"].to_numpy()

            n = len(features)

            if n < self.window_size:
                continue

            for start in range(n - self.window_size + 1):

                window = features[start:start + self.window_size]

                mean = window.mean(axis=0)
                max_ = window.max(axis=0)
                min_ = window.min(axis=0)
                last = window[-1]

                std = window.std(axis=0)
                delta = window[-1] - window[0]

                # slope 
                x = np.arange(self.window_size)
                slope = np.polyfit(x, window, 1)[0]

                aggregated = np.concatenate([mean, max_, min_, last, std, delta, slope])

                X.append(aggregated)

                for i in range (start + self.window_size, start + 2 * self.window_size - 1):
                    if i < n and labels[i] == 1:
                        Y.append(1)
                        break
                else:   
                    Y.append(0)        


            print(f"Processed patient {patient.patient_id}: Windows = {len(X)}\n")

        return np.array(X), np.array(Y)

    
    