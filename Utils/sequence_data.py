from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Tuple

import numpy as np

from Data.DataLoader import DataLoader
from Data.DataPreprocessing import DataPreprocessor, WINDOWING_VERSION
from Utils.main_helper_functions import log_patient_coverage
from Utils.model_artifacts import save_preprocessing_artifact


SEQUENCE_PRECOMPUTED_FILES = {
    "X_train": "X_seq_train.npy",
    "Y_train": "Y_seq_train.npy",
    "X_val": "X_seq_val.npy",
    "Y_val": "Y_seq_val.npy",
    "X_test": "X_seq_test.npy",
    "Y_test": "Y_seq_test.npy",
    "group_patient_ids_train": "group_patient_ids_seq_train.npy",
    "group_patient_ids_val": "group_patient_ids_seq_val.npy",
    "group_patient_ids_test": "group_patient_ids_seq_test.npy",
}


@dataclass(frozen=True)
class SequenceStandardizer:
    mean: np.ndarray
    std: np.ndarray
    mask_feature_index: int | None = None

    def transform(self, X: np.ndarray) -> np.ndarray:
        transformed = (X - self.mean.reshape(1, 1, -1)) / self.std.reshape(1, 1, -1)
        if self.mask_feature_index is not None:
            mask_idx = int(self.mask_feature_index)
            valid_mask = X[:, :, mask_idx] > 0.5
            transformed[:, :, mask_idx] = X[:, :, mask_idx]
            clinical_indices = [idx for idx in range(X.shape[2]) if idx != mask_idx]
            transformed[:, :, clinical_indices] = np.where(
                valid_mask[:, :, None],
                transformed[:, :, clinical_indices],
                0.0,
            )
        return transformed

    def save(self, path: str | Path) -> None:
        mask_index = -1 if self.mask_feature_index is None else int(self.mask_feature_index)
        np.savez(
            path,
            mean=self.mean.astype(np.float32),
            std=self.std.astype(np.float32),
            mask_feature_index=np.asarray(mask_index, dtype=np.int16),
        )

    @classmethod
    def load(cls, path: str | Path) -> "SequenceStandardizer":
        data = np.load(path)
        mask_index = int(data["mask_feature_index"]) if "mask_feature_index" in data else -1
        return cls(
            mean=data["mean"].astype(np.float32),
            std=data["std"].astype(np.float32),
            mask_feature_index=None if mask_index < 0 else mask_index,
        )

    @classmethod
    def fit(
        cls,
        X: np.ndarray,
        batch_size: int = 8192,
        mask_feature_index: int | None = None,
    ) -> "SequenceStandardizer":
        if X.ndim != 3:
            raise ValueError(f"Expected a 3D sequence array, got shape {X.shape}")

        n_features = X.shape[2]
        total_count = 0
        total_sum = np.zeros(n_features, dtype=np.float64)
        total_sq_sum = np.zeros(n_features, dtype=np.float64)

        for start in range(0, X.shape[0], batch_size):
            batch = np.asarray(X[start:start + batch_size], dtype=np.float64)
            if mask_feature_index is None:
                total_count += batch.shape[0] * batch.shape[1]
                total_sum += batch.sum(axis=(0, 1))
                total_sq_sum += np.square(batch).sum(axis=(0, 1))
            else:
                mask_idx = int(mask_feature_index)
                valid_mask = batch[:, :, mask_idx] > 0.5
                total_count += int(valid_mask.sum())
                total_sum += (batch * valid_mask[:, :, None]).sum(axis=(0, 1))
                total_sq_sum += (np.square(batch) * valid_mask[:, :, None]).sum(axis=(0, 1))

        mean = total_sum / max(total_count, 1)
        variance = total_sq_sum / max(total_count, 1) - np.square(mean)
        variance = np.maximum(variance, 1e-8)
        std = np.sqrt(variance)
        if mask_feature_index is not None:
            mean[int(mask_feature_index)] = 0.0
            std[int(mask_feature_index)] = 1.0

        return cls(
            mean=mean.astype(np.float32),
            std=std.astype(np.float32),
            mask_feature_index=mask_feature_index,
        )


def _all_sequence_files_exist(root: Path) -> bool:
    return all((root / filename).exists() for filename in SEQUENCE_PRECOMPUTED_FILES.values())


def _sequence_cache_metadata_path(root: Path) -> Path:
    return root / "sequence_cache_metadata.json"


def _sequence_cache_is_compatible(root: Path, process: DataPreprocessor) -> bool:
    metadata_path = _sequence_cache_metadata_path(root)
    if not metadata_path.exists():
        return False

    try:
        with metadata_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False

    expected = {
        "windowing_version": WINDOWING_VERSION,
        "window_size": process.window_size,
        "prediction_horizon": process.prediction_horizon,
        "include_missingness_indicators": process.include_missingness_indicators,
        "window_mode": process.window_mode,
        "min_history_hours": process.min_history_hours,
        "feature_count": len(process.get_sequence_feature_names()),
    }
    return all(metadata.get(key) == value for key, value in expected.items())


def _save_sequence_cache_metadata(root: Path, process: DataPreprocessor) -> None:
    metadata = {
        "windowing_version": WINDOWING_VERSION,
        "window_size": process.window_size,
        "prediction_horizon": process.prediction_horizon,
        "include_missingness_indicators": process.include_missingness_indicators,
        "window_mode": process.window_mode,
        "min_history_hours": process.min_history_hours,
        "feature_count": len(process.get_sequence_feature_names()),
    }
    with _sequence_cache_metadata_path(root).open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def _load_sequence_arrays(root: Path, mmap_mode: str | None) -> Tuple[np.ndarray, ...]:
    arrays = []
    for filename in SEQUENCE_PRECOMPUTED_FILES.values():
        arrays.append(np.load(root / filename, mmap_mode=mmap_mode))
    return tuple(arrays)


def _save_sequence_arrays(root: Path, arrays: Tuple[np.ndarray, ...]) -> None:
    for filename, array in zip(SEQUENCE_PRECOMPUTED_FILES.values(), arrays):
        np.save(root / filename, array)


def _save_sequence_preprocessing_artifact(
    results_dir: Path,
    process: DataPreprocessor,
    global_median,
) -> None:
    save_preprocessing_artifact(
        path=results_dir / "preprocessing" / "tabular_preprocessing.pkl",
        global_median=global_median,
        window_size=process.window_size,
        prediction_horizon=process.prediction_horizon,
        feature_names=process.get_engineered_feature_names(),
        include_missingness_indicators=process.include_missingness_indicators,
        window_mode=process.window_mode,
        min_history_hours=process.min_history_hours,
    )


def _ensure_sequence_preprocessing_artifact(root: Path, results_dir: Path, process: DataPreprocessor) -> None:
    artifact_path = results_dir / "preprocessing" / "tabular_preprocessing.pkl"
    if artifact_path.exists():
        return

    dataset_path = root / "Data" / "Dataset.csv"
    loader = DataLoader(str(dataset_path))
    patients = loader.load_all_patients()
    train_patients, _, _ = process.split_patients_train_val_test(
        patients,
        train_size=0.70,
        val_size=0.15,
        test_size=0.15,
        random_state=42,
    )
    global_median = process.compute_global_median(train_patients)
    _save_sequence_preprocessing_artifact(results_dir, process, global_median)


def create_and_load_sequence_model_data(
    data_dir: str,
    process: DataPreprocessor,
    force_recompute: bool = False,
    mmap_mode: str | None = "r",
    cache_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
) -> Tuple[np.ndarray, ...]:
    root = Path(data_dir)
    cache_root = Path(cache_dir) if cache_dir is not None else root
    results_root = Path(results_dir) if results_dir is not None else root / "Results"
    cache_root.mkdir(parents=True, exist_ok=True)
    dataset_path = root / "Data" / "Dataset.csv"

    if (
        not force_recompute
        and _all_sequence_files_exist(cache_root)
        and _sequence_cache_is_compatible(cache_root, process)
    ):
        print("Loading precomputed sequence data\n")
        _ensure_sequence_preprocessing_artifact(root, results_root, process)
        return _load_sequence_arrays(cache_root, mmap_mode=mmap_mode)

    print("Computing sequence data\n")

    loader = DataLoader(str(dataset_path))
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

    global_median = process.compute_global_median(train_patients)
    print("Computed global median for sequence preprocessing\n")
    _save_sequence_preprocessing_artifact(results_root, process, global_median)

    X_train, Y_train, group_patient_ids_train = process.create_sequence_windows(train_patients, global_median)
    log_patient_coverage("Sequence train", train_patients, group_patient_ids_train)

    X_val, Y_val, group_patient_ids_val = process.create_sequence_windows(val_patients, global_median)
    log_patient_coverage("Sequence validation", val_patients, group_patient_ids_val)

    X_test, Y_test, group_patient_ids_test = process.create_sequence_windows(test_patients, global_median)
    log_patient_coverage("Sequence test", test_patients, group_patient_ids_test)

    arrays = (
        X_train,
        Y_train,
        X_val,
        Y_val,
        X_test,
        Y_test,
        group_patient_ids_train,
        group_patient_ids_val,
        group_patient_ids_test,
    )
    _save_sequence_arrays(cache_root, arrays)
    _save_sequence_cache_metadata(cache_root, process)

    if mmap_mode is not None:
        return _load_sequence_arrays(cache_root, mmap_mode=mmap_mode)
    return arrays


def load_or_fit_sequence_standardizer(
    X_train: np.ndarray,
    scaler_path: str | Path,
    force_recompute: bool = False,
    mask_feature_index: int | None = None,
) -> SequenceStandardizer:
    scaler_path = Path(scaler_path)
    if scaler_path.exists() and not force_recompute:
        scaler = SequenceStandardizer.load(scaler_path)
        expected_features = int(X_train.shape[2])
        if scaler.mean.shape[0] == expected_features and scaler.mask_feature_index == mask_feature_index:
            print(f"Loading sequence scaler from {scaler_path}\n")
            return scaler
        print(
            "Sequence scaler does not match current preprocessing; "
            "refitting scaler.\n"
        )

    print("Fitting sequence scaler on train split\n")
    scaler = SequenceStandardizer.fit(X_train, mask_feature_index=mask_feature_index)
    scaler.save(scaler_path)
    return scaler
