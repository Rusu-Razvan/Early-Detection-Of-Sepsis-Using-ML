import numpy as np
import pandas as pd
import os
try:
    from .DataLoader import DataLoader, PatientRecord, FEATURE_COLUMNS, CLINICAL_FEATURES
except ImportError:
    from DataLoader import DataLoader, PatientRecord, FEATURE_COLUMNS, CLINICAL_FEATURES
from typing import List, Tuple, Dict, Optional
from sklearn.model_selection import train_test_split

IMPOSSIBLE_VALUES = {
    "FiO2": (0.21, 1.0),  # FiO2 should be between room air and pure oxygen
    "HCO3": (0.1, None),    # HCO3 should be positive
}

WINDOW_SIZE = 22
PREDICTION_HORIZON = 18

class DataPreprocessor:

    def __init__(self, window_size = WINDOW_SIZE, prediction_horizon = PREDICTION_HORIZON):
        if window_size < 2:
            raise ValueError("window_size must be >= 2 for slope computation")
        if prediction_horizon < 1:
            raise ValueError("prediction_horizon must be >= 1")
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

    
    def clean_values_before_fill(self, df: pd.DataFrame) -> pd.DataFrame:
        #some values in the dataset are impossible, 
        # for example FiO2 values below 0.21 or above 1.0, or HCO3 values below 0.1.
        df = df.copy()

        for column, (min_val, max_val) in IMPOSSIBLE_VALUES.items():
            if column in df.columns:
                df[column] = pd.to_numeric(df[column], errors="coerce")
                if min_val is not None:
                    df.loc[df[column] < min_val, column] = np.nan
                if max_val is not None:
                    df.loc[df[column] > max_val, column] = np.nan

        return df



    def compute_global_means(self, patients: List[PatientRecord]) -> pd.Series:
        cleaned_frames = [self.clean_values_before_fill(patient.data) for patient in patients]
        combined = pd.concat(cleaned_frames, ignore_index=True)
        return combined[FEATURE_COLUMNS].mean()



    def fill_missing_values(self, df: pd.DataFrame, global_means: Optional[pd.Series] = None) -> pd.DataFrame:
        df = self.clean_values_before_fill(df)
       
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

        df["ShockIndex"] = df["HR"] / df["SBP"]
        df["RespRatio"] = df["Resp"] / df["O2Sat"]
        df["Metabolic"] = df["Lactate"] / df["HCO3"]
        df["Perfusion"] = df["MAP"] / df["HR"]
        df["OxygenRatio"] = df["SaO2"] / df["FiO2"]

        return df
                                             
    

    def compute_features_for_window(self, window: np.ndarray) -> np.ndarray:

        mean = window.mean(axis=0)
        std = window.std(axis=0)
        min_ = window.min(axis=0)
        max_ = window.max(axis=0)
        last = window[-1]
        first = window[0]

        delta = last - first
        last_vs_mean = last - mean
        
        # Robust aggregations
        median = np.median(window, axis=0)
        q75 = np.percentile(window, 75, axis=0)
        q25 = np.percentile(window, 25, axis=0)
        iqr = q75 - q25
        last_vs_max = last - max_

        x = np.arange(len(window))
        slope = np.polyfit(x, window, 1)[0]

        return np.concatenate([
            mean, std, min_, max_, last,
            delta, last_vs_mean, slope,
            median, iqr, last_vs_max
        ])

    def get_engineered_feature_names(self) -> List[str]:
        base_features = FEATURE_COLUMNS + CLINICAL_FEATURES
        aggregations = [
            "mean",
            "std",
            "min",
            "max",
            "last",
            "delta",
            "last_vs_mean",
            "slope",
            "median",
            "iqr",
            "last_vs_max",
        ]
        return [f"{feature}_{agg}" for agg in aggregations for feature in base_features]


    def create_windows(
        self,
        patients: List[PatientRecord],
        global_means: Optional[pd.Series] = None,
        use_imputation: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

        print("Creating windows for patients.\n")

        X = []
        Y = []
        group_patient_ids = []
        excluded_insufficient_history = 0
        excluded_onset_too_early = 0
        patients_with_windows = 0

        

        for patient in patients:

            # print(f"Processing patient {patient.patient_id} ")

            df = patient.data.copy()
            if use_imputation:
                df = self.fill_missing_values(df, global_means)
            else:
                # Keep NaNs for models that can natively route missing values.
                # We still clean impossible values to NaN.
                df = self.clean_values_before_fill(df)

            df = self.add_clinical_features(df)
            # XGBoost handles NaN natively, but not infinities.
            df = df.replace([np.inf, -np.inf], np.nan)

            features = df[FEATURE_COLUMNS + CLINICAL_FEATURES].to_numpy()
            labels = df["SepsisLabel"].to_numpy()

            n = len(features)
            onset_indices = np.where(labels == 1)[0]
            first_onset = int(onset_indices[0]) if len(onset_indices) > 0 else None

            '''

            NEED AN OPTIMAL WAY TO MANAGE PATIENTS WITH TIME SERIES SHORTER THAN WINDOW SIZE

            #Making variable length windows causes a high reduction in class 1 recall, even tough it boost AUROC
            #A lot of patients end up having less than 3 windows pre-onset
            #which makes it impossible to trigger the 3 consecutive windows alert rule.
            #Even tough the scores contribute to finding a recall higher than 0.80 on validation
            #when evaluating, the recall dropped from almost 0.80 to around 0.50
            
            max_usable_len = n if first_onset is None else first_onset
            effective_window_size = min(self.window_size, max_usable_len)

            if effective_window_size < 2:
                if first_onset is not None and first_onset < 2:
                    excluded_onset_too_early += 1
                else:
                    excluded_insufficient_history += 1
                continue

            patient_window_count = 0
            '''

            if n < self.window_size:
                continue

            effective_window_size = self.window_size

            for start in range(n - effective_window_size + 1):

                # Keep only pre-onset windows for true early prediction.
                #In the dataset:
                # "SepsisLabel is 1 if t>=tsepsis−6 and 0 if t<tsepsis−6"
                #In order to detect sepsis 6 hours before actual irl onset,
                #we stop windows at the first positive label in the dataset, 
                # which is 6 hours before actual irl onset. 
                end = start + effective_window_size - 1
                if first_onset is not None and end >= first_onset:
                    break

                
                window = features[start:start + effective_window_size]

                aggregated = self.compute_features_for_window(window)


                X.append(aggregated)
                group_patient_ids.append(patient.patient_id)
                #patient_window_count += 1
                
                if first_onset is not None:
                # For the label of the window, we check if there is any positive label
                #  in the prediction horizon after the end of the window.
                    window_labels = labels[end:end + self.prediction_horizon]
                    Y.append(int(np.any(window_labels == 1)))
                else:
                    Y.append(0)        

                #Y.append(labels[end])

           # if patient_window_count > 0:
           #     patients_with_windows += 1

        '''
        excluded_total = excluded_insufficient_history + excluded_onset_too_early
        print(
            "Windowing summary: "
            f"input_patients={len(patients)}, "
            f"patients_with_windows={patients_with_windows}, "
            f"excluded_patients={excluded_total}, "
            f"total_windows={len(X)}"
        )
        if excluded_total > 0:
            print(
                "Exclusion reasons: "
                f"insufficient_history={excluded_insufficient_history}, "
                f"onset_too_early={excluded_onset_too_early}"
            )
        '''
        return (
            np.array(X, dtype=np.float32),
            np.array(Y, dtype=np.int8),
            np.array(group_patient_ids)
        )

'''

#TEMPORARY CODE FOR DEBUGGING NAN AND INF VALUES IN CLINICAL FEATURE RATIOS.
def main():

    def print_problematic_clinical_ratios(
        df: pd.DataFrame,
        big_ratio_threshold: float = 1000.0,
        max_rows: int = 10,
    ) -> None:
        ratio_specs = [
            ("ShockIndex", "HR", "SBP"),
            ("RespRatio", "Resp", "O2Sat"),
            ("Metabolic", "Lactate", "HCO3"),
            ("Perfusion", "MAP", "HR"),
            ("OxygenRatio", "SaO2", "FiO2"),
        ]

        for feature_name, numerator_name, denominator_name in ratio_specs:
            numerator = df[numerator_name]
            denominator = df[denominator_name]
            ratio = numerator / denominator

            invalid_mask = ratio.isna() | np.isinf(ratio.to_numpy()) | (ratio.abs() > big_ratio_threshold)
            if not invalid_mask.any():
                continue

            problematic = pd.DataFrame(
                {
                    "row_index": df.index,
                    numerator_name: numerator,
                    denominator_name: denominator,
                    feature_name: ratio,
                }
            )[invalid_mask]

            print(
                f"[ClinicalFeatureDebug] {feature_name}: found {len(problematic)} problematic rows "
                f"(NaN/Inf/abs>{big_ratio_threshold})."
            )
            print(problematic.head(max_rows).to_string(index=False))

    data_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(data_dir, "Dataset.csv")

    loader = DataLoader(dataset_path)
    process = DataPreprocessor()

    patients = loader.load_all_patients()
    train_patients, val_patients, test_patients = process.split_patients_train_val_test(patients)

    df = process.clean_values_before_fill(train_patients[0].data.copy())
    global_means = process.compute_global_means(train_patients)

    print(f"Computed global means for imputation:\n{global_means}\n")

    # Temporary debug: inspect one patient before window creation.
    if train_patients:
        debug_patient = train_patients[0]
        debug_df = process.fill_missing_values(debug_patient.data.copy(), global_means)
        print(f"Running ratio debug for patient {debug_patient.patient_id}")
        print_problematic_clinical_ratios(debug_df, big_ratio_threshold=1000.0)

    X_train_2, Y_train_2, group_patient_ids_train = process.create_windows(train_patients, global_means)
   
    #I want to print the numerator and denominator of the clinical feature for entries that are NaN or a 
    #really big number

    # X_train_2 is a NumPy matrix of engineered windows, not a raw DataFrame.
    # Keep ratio debug on patient DataFrames above.

    for patient in train_patients:
        patient_df = process.fill_missing_values(patient.data.copy(), global_means)
        print_problematic_clinical_ratios(patient_df, big_ratio_threshold=1000.0)

if __name__ == "__main__":
    main()
'''


    