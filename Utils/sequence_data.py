from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np

from Data.DataLoader import DataLoader
from Data.DataPreprocessing import DataPreprocessor
from Utils.main_helper_functions import log_patient_coverage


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

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean.reshape(1, 1, -1)) / self.std.reshape(1, 1, -1)

    def save(self, path: str | Path) -> None:
        np.savez(path, mean=self.mean.astype(np.float32), std=self.std.astype(np.float32))

    @classmethod
    def load(cls, path: str | Path) -> "SequenceStandardizer":
        data = np.load(path)
        return cls(
            mean=data["mean"].astype(np.float32),
            std=data["std"].astype(np.float32),
        )

    @classmethod
    def fit(cls, X: np.ndarray, batch_size: int = 8192) -> "SequenceStandardizer":
        if X.ndim != 3:
            raise ValueError(f"Expected a 3D sequence array, got shape {X.shape}")

        n_features = X.shape[2]
        total_count = 0
        total_sum = np.zeros(n_features, dtype=np.float64)
        total_sq_sum = np.zeros(n_features, dtype=np.float64)

        for start in range(0, X.shape[0], batch_size):
            batch = np.asarray(X[start:start + batch_size], dtype=np.float64)
            total_count += batch.shape[0] * batch.shape[1]
            total_sum += batch.sum(axis=(0, 1))
            total_sq_sum += np.square(batch).sum(axis=(0, 1))

        mean = total_sum / max(total_count, 1)
        variance = total_sq_sum / max(total_count, 1) - np.square(mean)
        variance = np.maximum(variance, 1e-8)
        std = np.sqrt(variance)

        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32))


def _all_sequence_files_exist(root: Path) -> bool:
    return all((root / filename).exists() for filename in SEQUENCE_PRECOMPUTED_FILES.values())


def _load_sequence_arrays(root: Path, mmap_mode: str | None) -> Tuple[np.ndarray, ...]:
    arrays = []
    for filename in SEQUENCE_PRECOMPUTED_FILES.values():
        arrays.append(np.load(root / filename, mmap_mode=mmap_mode))
    return tuple(arrays)


def _save_sequence_arrays(root: Path, arrays: Tuple[np.ndarray, ...]) -> None:
    for filename, array in zip(SEQUENCE_PRECOMPUTED_FILES.values(), arrays):
        np.save(root / filename, array)


def create_and_load_sequence_model_data(
    data_dir: str,
    process: DataPreprocessor,
    force_recompute: bool = False,
    mmap_mode: str | None = "r",
) -> Tuple[np.ndarray, ...]:
    root = Path(data_dir)
    dataset_path = root / "Data" / "Dataset.csv"

    if not force_recompute and _all_sequence_files_exist(root):
        print("Loading precomputed sequence data\n")
        return _load_sequence_arrays(root, mmap_mode=mmap_mode)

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
    _save_sequence_arrays(root, arrays)

    if mmap_mode is not None:
        return _load_sequence_arrays(root, mmap_mode=mmap_mode)
    return arrays


def load_or_fit_sequence_standardizer(
    X_train: np.ndarray,
    scaler_path: str | Path,
    force_recompute: bool = False,
) -> SequenceStandardizer:
    scaler_path = Path(scaler_path)
    if scaler_path.exists() and not force_recompute:
        print(f"Loading sequence scaler from {scaler_path}\n")
        return SequenceStandardizer.load(scaler_path)

    print("Fitting sequence scaler on train split\n")
    scaler = SequenceStandardizer.fit(X_train)
    scaler.save(scaler_path)
    return scaler
