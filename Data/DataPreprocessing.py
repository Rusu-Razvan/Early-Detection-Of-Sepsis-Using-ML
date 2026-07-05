import numpy as np
import pandas as pd

try:
    from .DataLoader import DataLoader, PatientRecord, FEATURE_COLUMNS, CLINICAL_FEATURES
except ImportError:
    from DataLoader import DataLoader, PatientRecord, FEATURE_COLUMNS, CLINICAL_FEATURES

from typing import Dict, List, Optional, Tuple
from sklearn.model_selection import train_test_split


IMPOSSIBLE_VALUES = {
    "FiO2": (0.21, 1.0),
    "HCO3": (0.1, None),
}

MISSINGNESS_COLUMNS = [feature for feature in FEATURE_COLUMNS if feature not in ("Age", "Gender")]

WINDOW_SIZE = 22
PREDICTION_HORIZON = 18
WINDOWING_VERSION = 3


class DataPreprocessor:
    def __init__(
        self,
        window_size=WINDOW_SIZE,
        prediction_horizon=PREDICTION_HORIZON,
        include_missingness_indicators: bool = True,
        window_mode: str = "fixed",
        min_history_hours: int = 6,
    ):
        if window_size < 2:
            raise ValueError("window_size must be >= 2 for slope computation")
        if prediction_horizon < 1:
            raise ValueError("prediction_horizon must be >= 1")
        if window_mode not in {"fixed", "flexible"}:
            raise ValueError("window_mode must be either 'fixed' or 'flexible'")
        if min_history_hours < 2:
            raise ValueError("min_history_hours must be >= 2 for slope computation")
        if min_history_hours > window_size:
            raise ValueError("min_history_hours cannot be greater than window_size")

        self.window_size = int(window_size)
        self.prediction_horizon = int(prediction_horizon)
        self.include_missingness_indicators = bool(include_missingness_indicators)
        self.window_mode = str(window_mode)
        self.min_history_hours = int(min_history_hours)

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

    def fill_missing_values(
        self,
        df: pd.DataFrame,
        global_means: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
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
        result = pd.DataFrame(index=df.index)
        cols_to_use = [column for column in MISSINGNESS_COLUMNS if column in df.columns]

        for column in cols_to_use:
            was_missing = df[column].isna().astype(np.float32)
            result[f"{column}_was_missing"] = was_missing
            result[f"{column}_hours_since"] = self._time_since_last_valid(df[column]).astype(np.float32)

        return result

    def _time_since_last_valid(self, series: pd.Series) -> pd.Series:
        result = pd.Series(np.nan, index=series.index, dtype=np.float32)
        last_valid_pos = -1

        for i, (_, value) in enumerate(series.items()):
            if not pd.isna(value):
                last_valid_pos = i
                result.iloc[i] = 0.0
            elif last_valid_pos >= 0:
                result.iloc[i] = float(i - last_valid_pos)
            else:
                result.iloc[i] = float(self.window_size)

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
        deterioration_rate = second_half_mean - first_half_mean
        cv = np.divide(std, np.abs(mean) + 1e-8)
        above_mean_fraction = (window > mean).mean(axis=0)

        return np.concatenate(
            [
                mean,
                std,
                min_,
                max_,
                last,
                delta,
                last_vs_mean,
                slope,
                median,
                iqr,
                last_vs_max,
                deterioration_rate,
                cv,
                above_mean_fraction,
            ]
        )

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

        names = [f"{feature}_{aggregation}" for aggregation in aggregations for feature in base_features]

        if self.include_missingness_indicators:
            for column in [c for c in MISSINGNESS_COLUMNS if c in FEATURE_COLUMNS]:
                names.append(f"{column}_missing_fraction")
                names.append(f"{column}_max_gap")
                names.append(f"{column}_last_gap")

        if self.window_mode == "flexible":
            names.extend(["window_length", "window_length_fraction"])

        return names

    def get_sequence_feature_names(self) -> List[str]:
        base_features = FEATURE_COLUMNS + CLINICAL_FEATURES
        names = list(base_features)

        if self.include_missingness_indicators:
            for column in MISSINGNESS_COLUMNS:
                names.append(f"{column}_was_missing")
                names.append(f"{column}_hours_since")

        if self.window_mode == "flexible":
            names.append("valid_history_mask")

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
            features = np.concatenate([features_raw, missingness_df.to_numpy(dtype=np.float32)], axis=1)
        else:
            features = features_raw

        if replace_remaining_nan:
            features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

        if "SepsisLabel" in filled_df.columns:
            labels = filled_df["SepsisLabel"].to_numpy(dtype=np.int8)
        else:
            labels = np.zeros(len(filled_df), dtype=np.int8)

        return features, labels, len(base_features)

    def _first_onset(self, labels: np.ndarray) -> Optional[int]:
        onset_indices = np.where(labels == 1)[0]
        return int(onset_indices[0]) if len(onset_indices) > 0 else None

    def _iter_window_bounds(self, n: int, first_onset: Optional[int]):
        if self.window_mode == "fixed":
            if n < self.window_size:
                return
            for start in range(n - self.window_size + 1):
                end = start + self.window_size - 1
                if first_onset is not None and end >= first_onset:
                    break
                yield start, end
            return

        usable_len = n if first_onset is None else first_onset
        if usable_len < self.min_history_hours:
            return

        for end in range(self.min_history_hours - 1, usable_len):
            start = max(0, end - self.window_size + 1)
            yield start, end

    def _label_for_window(self, labels: np.ndarray, end: int, first_onset: Optional[int]) -> int:
        if first_onset is None:
            return 0
        window_labels = labels[end + 1:end + 1 + self.prediction_horizon]
        return int(np.any(window_labels == 1))

    def _tabular_features_from_window(self, window: np.ndarray, n_raw: int) -> np.ndarray:
        window_raw = window[:, :n_raw]
        window_miss = window[:, n_raw:]

        parts = [self.compute_features_for_window(window_raw)]
        if self.include_missingness_indicators:
            parts.append(self._aggregate_missingness_window(window_miss))
        if self.window_mode == "flexible":
            window_length = float(len(window))
            parts.append(
                np.asarray(
                    [window_length, window_length / float(self.window_size)],
                    dtype=np.float32,
                )
            )

        return np.concatenate(parts).astype(np.float32, copy=False)

    def _sequence_window(self, features: np.ndarray, start: int, end: int) -> np.ndarray:
        window = features[start:end + 1]
        if self.window_mode == "fixed":
            return window.astype(np.float32, copy=False)

        valid_len = len(window)
        padded = np.zeros((self.window_size, features.shape[1] + 1), dtype=np.float32)
        padded[-valid_len:, :-1] = window
        padded[-valid_len:, -1] = 1.0
        return padded

    def create_windows(
        self,
        patients: List[PatientRecord],
        global_median: Optional[pd.Series] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        print("Creating windows for patients.\n")

        X = []
        Y = []
        group_patient_ids = []

        for patient in patients:
            features, labels, n_raw = self._prepare_patient_time_series_features(
                patient.data,
                global_median,
                replace_remaining_nan=False,
            )
            first_onset = self._first_onset(labels)

            for start, end in self._iter_window_bounds(len(features), first_onset):
                window = features[start:end + 1]
                X.append(self._tabular_features_from_window(window, n_raw))
                Y.append(self._label_for_window(labels, end, first_onset))
                group_patient_ids.append(patient.patient_id)

        return (
            np.array(X, dtype=np.float32).reshape(-1, len(self.get_engineered_feature_names())),
            np.array(Y, dtype=np.int8),
            np.array(group_patient_ids),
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
            first_onset = self._first_onset(labels)

            for start, end in self._iter_window_bounds(len(features), first_onset):
                X.append(self._sequence_window(features, start, end))
                Y.append(self._label_for_window(labels, end, first_onset))
                group_patient_ids.append(patient.patient_id)

        return (
            np.array(X, dtype=np.float32).reshape(-1, self.window_size, len(self.get_sequence_feature_names())),
            np.array(Y, dtype=np.int8),
            np.array(group_patient_ids),
        )

    def create_prediction_windows_from_dataframe(
        self,
        df: pd.DataFrame,
        global_median: Optional[pd.Series] = None,
    ) -> np.ndarray:
        min_required = self.window_size if self.window_mode == "fixed" else self.min_history_hours
        if len(df) < min_required:
            raise ValueError(
                f"Patient history has {len(df)} rows, but at least {min_required} are required"
            )

        features, _, n_raw = self._prepare_patient_time_series_features(
            df,
            global_median,
            replace_remaining_nan=False,
        )

        X = []
        for start, end in self._iter_window_bounds(len(features), first_onset=None):
            window = features[start:end + 1]
            X.append(self._tabular_features_from_window(window, n_raw))

        return np.array(X, dtype=np.float32).reshape(-1, len(self.get_engineered_feature_names()))

    def create_sequence_prediction_windows_from_dataframe(
        self,
        df: pd.DataFrame,
        global_median: Optional[pd.Series] = None,
    ) -> np.ndarray:
        min_required = self.window_size if self.window_mode == "fixed" else self.min_history_hours
        if len(df) < min_required:
            raise ValueError(
                f"Patient history has {len(df)} rows, but at least {min_required} are required"
            )

        features, _, _ = self._prepare_patient_time_series_features(
            df,
            global_median,
            replace_remaining_nan=True,
        )

        X = [
            self._sequence_window(features, start, end)
            for start, end in self._iter_window_bounds(len(features), first_onset=None)
        ]
        return np.array(X, dtype=np.float32).reshape(-1, self.window_size, len(self.get_sequence_feature_names()))

    def _aggregate_missingness_window(self, miss_window: np.ndarray) -> np.ndarray:
        if miss_window.size == 0:
            return np.array([], dtype=np.float32)

        n_pairs = miss_window.shape[1] // 2
        results = []

        for i in range(n_pairs):
            was_missing_col = miss_window[:, i * 2]
            hours_since_col = miss_window[:, i * 2 + 1]
            results.extend(
                [
                    was_missing_col.mean(),
                    hours_since_col.max(),
                    hours_since_col[-1],
                ]
            )

        return np.array(results, dtype=np.float32)
