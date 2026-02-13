import numpy as np
import pandas as pd
from DataLoader import PatientRecord, FEATURE_COLUMNS, DataLoader  
from typing import List, Tuple, Dict, Optional
from sklearn.model_selection import train_test_split
import os



class DataPreprocessor:

    def __init__(self, window_size = 6):
        self.window_size = window_size


    def split_patiens(self, patients: Dict[str, PatientRecord], test_size: float = 0.2, random_state: int = 42
                      ) -> Tuple[List[PatientRecord], List[PatientRecord]]:
        
        patient_list = list(patients.values())
        train_patients, test_patients = train_test_split(patient_list, test_size=test_size, random_state=random_state)

        return train_patients, test_patients
    

    def compute_global_means(self, train_patients: List[PatientRecord]) -> pd.Series:
        combined = pd.concat([patient.data for patient in train_patients], ignore_index=True)
        return combined[FEATURE_COLUMNS].mean()

    def fill_missing_values(self, df: pd.DataFrame, global_means: Optional[pd.Series] = None) -> pd.DataFrame:
        
        df = df.ffill().bfill()
        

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

            features = df[FEATURE_COLUMNS]
            labels = df["SepsisLabel"]
            
            n=len(df)
            if n<self.window_size:
                continue

            for start in range(0, n-self.window_size + 1):
                end = start + self.window_size
    
                window_features = features.iloc[start:end]
                window_label = labels.iloc[end-1]

                aggregated = self.aggregate_window(window_features)

                X.append(aggregated)
                Y.append(window_label)

            print(f"Processed patient {patient.patient_id}: Total windows so far = {len(X)}")



        return np.array(X), np.array(Y)


    def aggregate_window(self, window: pd.DataFrame) -> np.ndarray:

        aggregated_features = []

        for col in window.columns:
            values = window[col]

            aggregated_features.append(values.mean())
            aggregated_features.append(values.max())
            aggregated_features.append(values.min())
            aggregated_features.append(values.iloc[-1]) #last value

            #in the future, maybe I will add extended aggregation: std, delta, trend(slope)
            #maybe compare with and without

        return np.array(aggregated_features)



    
    