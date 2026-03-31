import numpy as np
import pandas as pd
from .DataLoader import PatientRecord, FEATURE_COLUMNS, CLINICAL_FEATURES
from typing import List, Tuple, Dict, Optional
from sklearn.model_selection import train_test_split




class DataPreprocessor:

    def __init__(self, window_size = 12, prediction_horizon = 6):
        self.window_size = window_size
        self.prediction_horizon = prediction_horizon

        


    def split_patients_train_val_test(
        self,
        patients: Dict[str, PatientRecord],
        train_size: float = 0.70,
        val_size: float = 0.15,
        test_size: float = 0.15,
        random_state: int = 42,
    ) -> Tuple[List[PatientRecord], List[PatientRecord], List[PatientRecord]]:

        if abs((train_size + val_size + test_size) - 1.0) > 1e-9:
            raise ValueError("train_size + val_size + test_size must sum to 1.0")

        patient_list = list(patients.values())
        labels_per_patient = [patient.has_sepsis() for patient in patient_list]

        train_val_patients, test_patients, train_val_labels, _ = train_test_split(
            patient_list,
            labels_per_patient,
            test_size=test_size,
            random_state=random_state,
            stratify=labels_per_patient,
        )

        val_ratio_within_train_val = val_size / (train_size + val_size)

        train_patients, val_patients = train_test_split(
            train_val_patients,
            test_size=val_ratio_within_train_val,
            random_state=random_state,
            stratify=train_val_labels,
        )

        return train_patients, val_patients, test_patients


    '''def split_patiens(
        self,
        patients: Dict[str, PatientRecord],
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> Tuple[List[PatientRecord], List[PatientRecord]]:
        
        patient_list = list(patients.values())
        labels_per_patient = [patient.has_sepsis() for patient in patient_list]
        train_patients, test_patients = train_test_split(
            patient_list,
            test_size=test_size,
            random_state=random_state,
            stratify=labels_per_patient,
        )
        return train_patients, test_patients
    '''



    def compute_global_means(self, train_patients: List[PatientRecord]) -> pd.Series:
        combined = pd.concat([patient.data for patient in train_patients], ignore_index=True)
        return combined[FEATURE_COLUMNS].mean()




    def fill_missing_values(self, df: pd.DataFrame, global_means: Optional[pd.Series] = None) -> pd.DataFrame:
        
        df = df.ffill()
        
        if df["Gender"].mode().empty:
            df["Gender"] = df["Gender"].fillna(0)
        else:
            df["Gender"] = df["Gender"].fillna(df["Gender"].mode()[0])


        if global_means is not None and not global_means.empty:
            df = df.fillna(global_means)
        return df




    def add_clinical_features(self, df: pd.DataFrame) -> pd.DataFrame:

        df = df.copy()

        eps = 1e-6

        df["ShockIndex"] = df["HR"] / (df["SBP"] + eps)
        df["RespRatio"] = df["Resp"] / (df["O2Sat"] + eps)
        df["Metabolic"] = df["Lactate"] / (df["HCO3"] + eps)
        df["Perfusion"] = df["MAP"] / (df["HR"] + eps)
        df["OxygenRatio"] = df["SaO2"] / (df["FiO2"] + eps)

        return df

    

    def compute_features_for_window(self, window: np.ndarray) -> np.ndarray:

        mean = window.mean(axis=0)
        std = window.std(axis=0)
        min_ = window.min(axis=0)
        max_ = window.max(axis=0)
        last = window[-1]
        first = window[0]

        delta = last - first
        range_ = max_ - min_
        last_vs_mean = last - mean

        x = np.arange(len(window))
        slope = np.polyfit(x, window, 1)[0]

        diff = np.diff(window, axis=0)
        mean_diff = diff.mean(axis=0)

        return np.concatenate([
            mean, std, min_, max_, last,
            delta, range_, last_vs_mean,
            slope, mean_diff
        ])


    def create_windows(self, patients: List[PatientRecord], global_means: Optional[pd.Series] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

        print("Creating windows for patients.\n")

        X = []
        Y = []
        group_patient_ids = []

        for patient in patients:

            # print(f"Processing patient {patient.patient_id} ")

            df = patient.data.copy()
            df = self.fill_missing_values(df, global_means)

            df = self.add_clinical_features(df)

            features = df[FEATURE_COLUMNS + CLINICAL_FEATURES].to_numpy()
            labels = df["SepsisLabel"].to_numpy()

            n = len(features)
            onset_indices = np.where(labels == 1)[0]
            first_onset = int(onset_indices[0]) if len(onset_indices) > 0 else None

            if n < self.window_size:
                continue

            for start in range(n - self.window_size + 1):

                # Keep only pre-onset windows for true early prediction.
                #In the dataset:
                # SepsisLabel is 1 if t>=tsepsis−6 and 0 if t<tsepsis−6
                #So then the actual irl onset is 6 hours afer first positive label
                #That means the we will go 5 hours after first postive label
                end = start + self.window_size - 1
                if first_onset is not None and end >= first_onset + 5:
                    break

                
                window = features[start:start + self.window_size]

                aggregated = self.compute_features_for_window(window)


                X.append(aggregated)
                group_patient_ids.append(patient.patient_id)

                ''' for i in range (start + self.window_size, start + self.window_size + self.prediction_horizon):
                    if i < n and labels[i] == 1:
                        Y.append(1)
                        break
                else:   
                    Y.append(0)'''
                Y.append(labels[end])



    #        print(f"Processed patient {patient.patient_id}: Windows = {len(X)}\n")

        return np.array(X), np.array(Y), np.array(group_patient_ids)

    
    