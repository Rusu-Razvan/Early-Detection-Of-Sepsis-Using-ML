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



    def compute_global_means(self, train_patients: List[PatientRecord]) -> pd.Series:
        cleaned_frames = [self.clean_values_before_fill(patient.data) for patient in train_patients]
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


    def create_windows(self, patients: List[PatientRecord], global_means: Optional[pd.Series] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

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

            df = self.fill_missing_values(df, global_means)

            df = self.add_clinical_features(df)

            features = df[FEATURE_COLUMNS + CLINICAL_FEATURES].to_numpy()
            labels = df["SepsisLabel"].to_numpy()

            n = len(features)
            onset_indices = np.where(labels == 1)[0]
            first_onset = int(onset_indices[0]) if len(onset_indices) > 0 else None

            max_usable_len = n if first_onset is None else first_onset
            effective_window_size = min(self.window_size, max_usable_len)

            if effective_window_size < 2:
                if first_onset is not None and first_onset < 2:
                    excluded_onset_too_early += 1
                else:
                    excluded_insufficient_history += 1
                continue

            patient_window_count = 0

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
                patient_window_count += 1
                
                if first_onset is not None:
                # For the label of the window, we check if there is any positive label
                #  in the prediction horizon after the end of the window.
                    window_labels = labels[end:end + self.prediction_horizon]
                    Y.append(int(np.any(window_labels == 1)))
                else:
                    Y.append(0)        

                #Y.append(labels[end])

            if patient_window_count > 0:
                patients_with_windows += 1



    #        print(f"Processed patient {patient.patient_id}: Windows = {len(X)}\n")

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

        return (
            np.array(X, dtype=np.float32),
            np.array(Y, dtype=np.int8),
            np.array(group_patient_ids)
        )


    def extend_important_features(
        self,
        X: np.ndarray,
        feature_names: List[str],
        important_features: List[str]
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Extend top 20 important base features with selective aggregations:
        - CV (Coefficient of Variation) = std / mean (captures variability)
        - Trend = delta / window_size (captures rate of change)
        - Kurtosis proxy = range / std (captures tail behavior)
        
        Returns:
            - X_extended: Original features + new aggregations for important features
            - extended_names: Names of all columns in X_extended
        """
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
        
        # Extract unique base feature names from important_features (top 20)
        important_base_features = []
        for fname in important_features[:20]:  
            for base in base_features:
                if fname.startswith(base + "_"):
                    if base not in important_base_features:
                        important_base_features.append(base)
                    break
        
        # Start with original X
        extended_X_list = [X]
        extended_names = list(feature_names)
        
        # For each important base feature, compute and add new aggregations
        for base_feature in important_base_features:
            feature_cols = {}
            
            # Find indices for each aggregation of this base feature
            for agg in aggregations:
                col_name = f"{base_feature}_{agg}"
                if col_name in feature_names:
                    feature_cols[agg] = feature_names.index(col_name)
            
            if not feature_cols:
                continue
            '''
            # 1. Coefficient of Variation = std / mean (relative variability)
            if "mean" in feature_cols and "std" in feature_cols:
                mean_col = X[:, feature_cols["mean"]]
                std_col = X[:, feature_cols["std"]]
                cv = np.divide(std_col, np.abs(mean_col) + 1e-8)
                extended_X_list.append(cv.reshape(-1, 1))
                extended_names.append(f"{base_feature}_cv")
            
            # 2. Kurtosis robust = IQR / std (tail behavior, robust to outliers)
             if "iqr" in feature_cols and "std" in feature_cols:
                iqr_col = X[:, feature_cols["iqr"]]
                std_col = X[:, feature_cols["std"]]
                kurtosis_robust = np.divide(iqr_col, np.abs(std_col) + 1e-8)
                extended_X_list.append(kurtosis_robust.reshape(-1, 1))
                extended_names.append(f"{base_feature}_kurtosis_robust")
            
            # 3. Skewness robust = (mean - median) / std (Pearson's skewness coefficient)
            if "mean" in feature_cols and "median" in feature_cols and "std" in feature_cols:
                mean_col = X[:, feature_cols["mean"]]
                median_col = X[:, feature_cols["median"]]
                std_col = X[:, feature_cols["std"]]
                skewness_robust = np.divide(mean_col - median_col, np.abs(std_col) + 1e-8)
                extended_X_list.append(skewness_robust.reshape(-1, 1))
                extended_names.append(f"{base_feature}_skewness_robust")
            
            # 4. Autocorrelation lag-1 proxy = slope / std (temporal persistence)
            if "slope" in feature_cols and "std" in feature_cols:
                slope_col = X[:, feature_cols["slope"]]
                std_col = X[:, feature_cols["std"]]
                autocorr_proxy = np.divide(slope_col, np.abs(std_col) + 1e-8)
                extended_X_list.append(autocorr_proxy.reshape(-1, 1))
                extended_names.append(f"{base_feature}_autocorr_proxy")
            
            # 5. Log entropy = log(std) (nonlinear transformation of variability)
            if "std" in feature_cols:
                std_col = X[:, feature_cols["std"]]
                log_entropy = np.log(np.abs(std_col) + 1e-8)
                extended_X_list.append(log_entropy.reshape(-1, 1))
                extended_names.append(f"{base_feature}_log_entropy")
            
            # 6. Peak to last = max - last (deterioration indicator: negative = recovering)
            if "max" in feature_cols and "last" in feature_cols:
                max_col = X[:, feature_cols["max"]]
                last_col = X[:, feature_cols["last"]]
                peak_to_last = max_col - last_col
                extended_X_list.append(peak_to_last.reshape(-1, 1))
                extended_names.append(f"{base_feature}_peak_to_last")
            '''
        X_extended = np.hstack(extended_X_list)
        
        print(f"Extended features: {X.shape[1]} -> {X_extended.shape[1]} columns")
        print(f"Important base features extended: {len(important_base_features)} features")
        print(f"New aggregations per feature: CV, Kurtosis_robust, Skewness_robust, Autocorr_proxy, Log_entropy, Peak_to_last (6 total)")
        
        return X_extended, extended_names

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


    