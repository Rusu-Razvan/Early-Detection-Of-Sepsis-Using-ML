import numpy as np
import pandas as pd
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

MISSINGNESS_COLUMNS = [f for f in FEATURE_COLUMNS if f not in ("Age", "Gender")]

WINDOW_SIZE = 22
PREDICTION_HORIZON = 18
WINDOWING_VERSION = 2

class DataPreprocessor:

    def __init__(
        self,
        window_size = WINDOW_SIZE,
        prediction_horizon = PREDICTION_HORIZON,
        include_missingness_indicators: bool = True,
    ):
        if window_size < 2:
            raise ValueError("window_size must be >= 2 for slope computation")
        if prediction_horizon < 1:
            raise ValueError("prediction_horizon must be >= 1")
        self.window_size = window_size
        self.prediction_horizon = prediction_horizon
        self.include_missingness_indicators = bool(include_missingness_indicators)

        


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



    def compute_global_median(self, patients: List[PatientRecord]) -> pd.Series:
        cleaned_frames = [self.clean_values_before_fill(patient.data) for patient in patients]
        combined = pd.concat(cleaned_frames, ignore_index=True)
        return combined[FEATURE_COLUMNS].median()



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

    
    def _compute_missingness_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculat pe DataFrame-ul RAW, inainte de orice fill.
        Returneaza doua coloane per feature:
        - {col}_was_missing  : 1 daca valoarea era NaN, 0 altfel
        - {col}_hours_since  : ore de la ultima masurare valida (0 daca masurat acum)
        """
        result = pd.DataFrame(index=df.index)
    
        cols_to_use = [c for c in MISSINGNESS_COLUMNS if c in df.columns]
    
        for col in cols_to_use:
            # Missingness binary flag
            was_missing = df[col].isna().astype(np.float32)
            result[f"{col}_was_missing"] = was_missing
        
            # Time since last valid measurement (in hours = timesteps pentru dataset-ul tau)
            hours_since = self._time_since_last_valid(df[col])
            result[f"{col}_hours_since"] = hours_since.astype(np.float32)
    
        return result

    def _time_since_last_valid(self, series: pd.Series) -> pd.Series:
        """
        Pentru fiecare timestep, returneaza cate timestep-uri au trecut
        de la ultima valoare non-NaN.
        Daca valoarea curenta e valida → 0
        Daca sunt NaN consecutive → 1, 2, 3, ...
        La inceputul seriei inainte de prima valoare valida → NaN → umplut cu window_size
        """
        result = pd.Series(np.nan, index=series.index, dtype=np.float32)
        last_valid_pos = -1
    
        for i, (idx, val) in enumerate(series.items()):
            if not pd.isna(val):
                last_valid_pos = i
                result.iloc[i] = 0.0
            else:
                if last_valid_pos >= 0:
                    result.iloc[i] = float(i - last_valid_pos)
                else:
                    # Nu am vazut inca nicio valoare valida
                    result.iloc[i] = float(self.window_size)  # valoare sentinel
    
        return result


    def add_clinical_features(self, df: pd.DataFrame) -> pd.DataFrame:

        df = df.copy()

        df["ShockIndex"] = df["HR"] / df["SBP"]
        df["RespRatio"] = df["Resp"] / df["O2Sat"]
        df["Metabolic"] = df["Lactate"] / df["HCO3"]
        df["Perfusion"] = df["MAP"] / df["HR"]
        df["OxygenRatio"] = df["SaO2"] / df["FiO2"]
        df["Lact/Creat"] = df["Lactate"] / df["Creatinine"] 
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

        half = len(window) // 2
        first_half_mean = window[:half].mean(axis=0)
        second_half_mean = window[half:].mean(axis=0)
    
        # Rata de deteriorare — diferenta dintre cele doua jumatati
        # Mai robusta decat slope liniar
        deterioration_rate = second_half_mean - first_half_mean

        # Coefficient of variation — variabilitate relativa
        # Util pentru HR, Resp unde variabilitatea relativa conteaza
        cv = np.divide(std, np.abs(mean) + 1e-8)

        # Time above threshold proxy — cate valori sunt in zona critica
        # Exemplu: cate masuratori din fereastra au HR > media ferestrei
        # RF poate invata asta dar e o informatie de distributie utila
        above_mean_fraction = (window > mean).mean(axis=0)

        #i want to add missigness flag and time_since_last_measurement for each feature
        

        return np.concatenate([
            mean, std, min_, max_, last,
            delta, last_vs_mean, slope,
            median, iqr, last_vs_max,
            deterioration_rate, cv, above_mean_fraction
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
            "deterioration_rate",
            "cv",
            "above_mean_fraction",
        ]

        names = [f"{feat}_{agg}" for agg in aggregations for feat in base_features]

        if self.include_missingness_indicators:
            miss_cols = [c for c in MISSINGNESS_COLUMNS if c in FEATURE_COLUMNS]

            for col in miss_cols:
                names.append(f"{col}_missing_fraction")
                names.append(f"{col}_max_gap")
                names.append(f"{col}_last_gap")
    
        return names

    def get_sequence_feature_names(self) -> List[str]:
        base_features = FEATURE_COLUMNS + CLINICAL_FEATURES
        names = list(base_features)

        if self.include_missingness_indicators:
            for col in MISSINGNESS_COLUMNS:
                names.append(f"{col}_was_missing")
                names.append(f"{col}_hours_since")

        return names

    def _prepare_patient_time_series_features(
        self,
        df: pd.DataFrame,
        global_median: Optional[pd.Series] = None,
        replace_remaining_nan: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        raw_df = df.copy()
        missingness_df = (
            self._compute_missingness_features(raw_df)
            if self.include_missingness_indicators
            else pd.DataFrame(index=raw_df.index)
        )

        filled_df = self.fill_missing_values(raw_df, global_median)
        filled_df = self.add_clinical_features(filled_df)
        filled_df = filled_df.replace([np.inf, -np.inf], np.nan)

        base_features = FEATURE_COLUMNS + CLINICAL_FEATURES
        features_raw = filled_df[base_features].to_numpy(dtype=np.float32)
        if self.include_missingness_indicators:
            features_miss = missingness_df.to_numpy(dtype=np.float32)
            features = np.concatenate([features_raw, features_miss], axis=1)
        else:
            features = features_raw
        if replace_remaining_nan:
            features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

        if "SepsisLabel" in filled_df.columns:
            labels = filled_df["SepsisLabel"].to_numpy(dtype=np.int8)
        else:
            labels = np.zeros(len(filled_df), dtype=np.int8)
        n_raw = len(base_features)

        return features, labels, n_raw


    def create_windows(
        self,
        patients: List[PatientRecord],
        global_median: Optional[pd.Series] = None,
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

            features, labels, n_raw = self._prepare_patient_time_series_features(
                patient.data,
                global_median,
                replace_remaining_nan=False,
            )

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

                window_raw  = window[:, :n_raw]   # raw + clinical features
                window_miss = window[:, n_raw:]   # missingness features
            
                aggregated_raw  = self.compute_features_for_window(window_raw)
                if self.include_missingness_indicators:
                    aggregated_miss = self._aggregate_missingness_window(window_miss)
                    aggregated = np.concatenate([aggregated_raw, aggregated_miss])
                else:
                    aggregated = aggregated_raw
                X.append(aggregated)
                group_patient_ids.append(patient.patient_id)
                #patient_window_count += 1
                
                if first_onset is not None:
                # For the label of the window, we check if there is any positive label
                #  in the prediction horizon after the end of the window.
                    window_labels = labels[end + 1:end + 1 + self.prediction_horizon]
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

    def create_sequence_windows(
        self,
        patients: List[PatientRecord],
        global_median: Optional[pd.Series] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        print("Creating sequence windows for patients.\n")

        X = []
        Y = []
        group_patient_ids = []

        for patient in patients:
            features, labels, _ = self._prepare_patient_time_series_features(
                patient.data,
                global_median,
                replace_remaining_nan=True,
            )

            n = len(features)
            if n < self.window_size:
                continue

            onset_indices = np.where(labels == 1)[0]
            first_onset = int(onset_indices[0]) if len(onset_indices) > 0 else None

            for start in range(n - self.window_size + 1):
                end = start + self.window_size - 1
                if first_onset is not None and end >= first_onset:
                    break

                X.append(features[start:start + self.window_size])
                group_patient_ids.append(patient.patient_id)

                if first_onset is not None:
                    horizon_labels = labels[end + 1:end + 1 + self.prediction_horizon]
                    Y.append(int(np.any(horizon_labels == 1)))
                else:
                    Y.append(0)

        return (
            np.array(X, dtype=np.float32),
            np.array(Y, dtype=np.int8),
            np.array(group_patient_ids),
        )

    def create_prediction_windows_from_dataframe(
        self,
        df: pd.DataFrame,
        global_median: Optional[pd.Series] = None,
    ) -> np.ndarray:
        """
        Builds tabular model windows for an unlabeled patient history.
        The input rows must be in chronological order.
        """
        if len(df) < self.window_size:
            raise ValueError(
                f"Patient history has {len(df)} rows, but at least {self.window_size} are required"
            )

        features, _, n_raw = self._prepare_patient_time_series_features(
            df,
            global_median,
            replace_remaining_nan=False,
        )

        X = []
        for start in range(len(features) - self.window_size + 1):
            window = features[start:start + self.window_size]
            window_raw = window[:, :n_raw]
            window_miss = window[:, n_raw:]
            aggregated_raw = self.compute_features_for_window(window_raw)
            if self.include_missingness_indicators:
                aggregated_miss = self._aggregate_missingness_window(window_miss)
                X.append(np.concatenate([aggregated_raw, aggregated_miss]))
            else:
                X.append(aggregated_raw)

        return np.array(X, dtype=np.float32)

    def create_sequence_prediction_windows_from_dataframe(
        self,
        df: pd.DataFrame,
        global_median: Optional[pd.Series] = None,
    ) -> np.ndarray:
        """
        Builds sequence-model windows for an unlabeled patient history.
        The input rows must be in chronological order.
        """
        if len(df) < self.window_size:
            raise ValueError(
                f"Patient history has {len(df)} rows, but at least {self.window_size} are required"
            )

        features, _, _ = self._prepare_patient_time_series_features(
            df,
            global_median,
            replace_remaining_nan=True,
        )

        X = [
            features[start:start + self.window_size]
            for start in range(len(features) - self.window_size + 1)
        ]
        return np.array(X, dtype=np.float32)

    def _aggregate_missingness_window(self, miss_window: np.ndarray) -> np.ndarray:
        """
        miss_window shape: (window_size, n_miss_cols * 2)
        Columns alternate: was_missing_0, hours_since_0, was_missing_1, hours_since_1, ...
        """
        if miss_window.size == 0:
            return np.array([], dtype=np.float32)

        n_pairs = miss_window.shape[1] // 2
        results = []
    
        for i in range(n_pairs):
            was_missing_col = miss_window[:, i * 2]
            hours_since_col = miss_window[:, i * 2 + 1]
        
            missing_fraction = was_missing_col.mean()      # fraction of window that was missing
            max_gap          = hours_since_col.max()        # longest gap in window
            last_gap         = hours_since_col[-1]          # gap at end of window
        
            results.extend([missing_fraction, max_gap, last_gap])
    
        return np.array(results, dtype=np.float32)

